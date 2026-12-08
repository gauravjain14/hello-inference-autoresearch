use std::collections::{HashMap, HashSet};
use std::fmt;
use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::Arc;

use crate::{RequestId, SequenceStep};

use super::kv::{
    BlockCopy, KvBlockTable, KvGroupLayout, KvGroupPlan, KvLayout, KvPlanError, KvRetention,
    StateCheckpointSlot, StateCopy, StatePlan,
};
use super::paged::{
    CachePool, CachePoolError, CachedPages, GroupDemand, GroupId, PageAccessClaim, PageHandle,
    RequestPages, RetireRequestFailure, SequenceId, WriterAccessLease,
};
use super::prefix::{PrefixCache, PrefixHash};
pub use super::prefix::{PrefixIdentity, PrefixKey};

/// A point-in-time inventory of the shared physical cache pool.
///
/// Slabs are fungible across groups; group block counts are not independent
/// capacity partitions. Reclaimable storage excludes live requests and all
/// outstanding device access, including retired overlapped executions.
#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize)]
pub struct CacheMetrics {
    pub capacity_slabs: u32,
    pub free_slabs: u32,
    pub occupied_slabs: u32,
    pub reclaimable_slabs: u32,
    pub groups: Vec<CacheGroupMetrics>,
    pub prefix: Option<PrefixCacheMetrics>,
    pub storage_pending: u64,
    /// Blocks held by outstanding storage operations: a write-through copy holds its prefix's pages until it
    /// retires (`store_prefix`), a load the pages it fills.
    pub storage_store_blocks: u64,
    pub storage_load_blocks: u64,
}

/// Physical block usage for an ordered runner-declared cache group.
#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize)]
pub struct CacheGroupMetrics {
    pub group: u32,
    /// Full history (`kv`), sliding-window history (`swa`), or `recurrent`.
    pub pool: &'static str,
    pub block_tokens: u32,
    pub blocks_per_slab: u32,
    pub occupied_slabs: u32,
    pub reclaimable_slabs: u32,
    pub occupied_blocks: u64,
    /// Blocks held by at least one prefix segment, including live requests.
    pub cached_blocks: u64,
    /// Blocks freed by retiring every cached prefix, with requests unchanged.
    pub reclaimable_blocks: u64,
    /// Blocks with outstanding device read or write leases.
    pub pinned_blocks: u64,
    /// Unoccupied slots in slabs currently bound to this group.
    pub free_blocks: u64,
    /// Block-rounded token capacity; recurrent checkpoints are not tokens.
    pub occupied_tokens: Option<u64>,
    pub reclaimable_tokens: Option<u64>,
}

/// Prefix LRU counters. Reclaimed storage counts actual physical frees during
/// eviction; evicting an ancestor or a live request's prefix may free nothing.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, serde::Serialize)]
pub struct PrefixCacheMetrics {
    pub entries: u64,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub reclaimed_blocks: u64,
    pub reclaimed_slabs: u64,
    /// Prefix-storage operations whose provider failed.
    pub storage_failures: u64,
    /// State checkpoints published into the prefix cache.
    pub state_checkpoints_published: u64,
    /// State checkpoints not published because their sliding-window share would freeze a ring page the request had
    /// already written past them (`writes_into_shared_ring`).
    pub state_checkpoints_dropped_ring: u64,
    /// State checkpoints not published because a wide lease may already have overwritten their read window.
    pub state_checkpoints_dropped_window: u64,
    /// Copy-on-write replacements of a page holding written positions (release builds; `CachePoolError::LiveBlockCopy`
    /// in debug builds). Must stay zero: nonzero means a path still loses written keys.
    pub live_block_copies: u64,
    /// Release builds: cached snapshots evicted so a page holding written positions regained writes in place instead
    /// of being copied on write. Expected zero (window-only checkpoints never freeze such a page).
    pub live_block_evictions: u64,
    /// Published state checkpoints whose sliding-window groups share only their read window (the rest of the ring is
    /// the group's placeholder).
    pub state_checkpoints_window_only: u64,
}

pub type PrefixStorageGroup = (u32, Vec<(u32, u32)>);
pub type StorageOp = Box<dyn PrefixStorageOperation>;
pub trait PrefixStorageOperation: fmt::Debug + Send + Sync {
    /// `None` while buffer access may be outstanding. A terminal result is a
    /// lookup's matched length or a transfer's success (zero for a miss), or
    /// the provider's failure once its buffer access has finished.
    fn poll(&mut self, wait: bool) -> Option<Result<u32, String>>;
}
pub trait PrefixStorage: fmt::Debug + Send + Sync {
    /// Return the longest stored prefix at a multiple of the reader's checkpoint alignment.
    fn lookup(&mut self, key: &PrefixKey<'_>, checkpoint_alignment: u32) -> StorageOp;
    fn transfer(
        &mut self,
        key: &PrefixKey<'_>,
        groups: &[PrefixStorageGroup],
        load: bool,
    ) -> StorageOp;
    /// Whether the provider takes `evicted` hints (RESIN_HOST_TIER_EVICTION_HINT=1). Asked once, when it is attached.
    fn wants_eviction_hints(&self) -> bool {
        false
    }
    /// The device prefix cache evicted the snapshot of the prefix whose digest is `digest` (`PrefixKey::hash`, the
    /// same SHA-256 the provider's own keys are made of; `namespaced`: the key had a namespace), a snapshot the
    /// provider was offered or restored: the provider's copy is now the only one. A hint only: no buffers, no
    /// result, and nothing it does reaches the engine.
    fn evicted(&mut self, _namespaced: bool, _digest: &[u8; 32]) {}
}
type StorageJob = (StorageOp, u64, PrefixKey<'static>, Option<RequestPages>);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PrefixStoragePolicy {
    WriteThrough,
    WriteThroughSelective,
}

/// What a provider failure does once its operation has released its pages.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum PrefixStorageErrors {
    /// Report the first failure of a poll to the caller.
    #[default]
    Raise,
    /// Detach the tier and keep serving; outstanding operations still drain.
    Disable,
}

#[derive(Debug)]
pub struct PagedKvResources {
    layout: KvLayout,
    pool: CachePool,
    prefix_cache: Option<PrefixCache<super::paged::CachedPages>>,
    pub(crate) storage: Option<(Box<dyn PrefixStorage>, NonZeroUsize, PrefixStoragePolicy)>,
    storage_failures: u64,
    jobs: Vec<StorageJob>,
    prefix_reclaimed_blocks: u64,
    prefix_reclaimed_slabs: u64,
    batch_active: bool,
    state_resources: HashMap<u64, StateResources>,
    boundary_restores: HashMap<u64, Vec<BoundaryRestore>>,
    state_groups: Vec<bool>,
    state_demands: Vec<GroupDemand>,
    boundary_groups: Vec<usize>,
    last_snapshot_id: u64,
    checkpoint_interval: u32,
    latest_prefixes: HashMap<u64, (PrefixHash, u32)>,
    /// Each request's newest snapshot published from inside its prompt (a prefill step that does not sample: a chunk
    /// end or the tail split below the prompt's end). Once the prompt has ended, that snapshot is the prompt boundary:
    /// it is retained rather than dropped for the request's later snapshots, so a repeat or a retry of the same
    /// prompt, which a lookup caps at its length - 1, resumes there (docs/inkling_prefix_reuse.md).
    prompt_boundaries: HashMap<u64, PrefixHash>,
    /// Release builds: copy-on-write replacements of a page holding written positions (`live_block_copies`).
    live_block_copies: std::sync::atomic::AtomicU64,
    /// Release builds: cached snapshots evicted so a written page regained writes in place (`guard_live_copies`).
    live_block_evictions: u64,
    /// State checkpoints that shared only their read window (`share_request_window`).
    state_checkpoints_window_only: u64,
    state_checkpoints_published: u64,
    state_checkpoints_dropped_ring: u64,
    state_checkpoints_dropped_window: u64,
    /// The snapshot each active request resumed from (`RESIN_STACK_TURN_EVICTION`).
    resumed: HashMap<u64, PrefixHash>,
    /// RESIN_RESTORE_AT_ADMIT (set by the engine): a finished lookup reports the stored length without allocating
    /// pages or loading; the engine starts the load at admission (`begin_load`).
    pub(crate) defer_loads: bool,
    /// The attached provider takes `evicted` hints (`PrefixStorage::wants_eviction_hints`, asked when attached).
    pub(crate) eviction_hints: bool,
    /// RESIN_PROMPT_BOUNDARY_WRITE_THROUGH=1 (at construction; the engine's setter): once a request's prompt has ended,
    /// its boundary snapshot keeps normal recency and is offered to prefix storage at once. Off: it is retained first in
    /// line to evict until hit, and reaches storage only if something stores it later.
    pub(crate) boundary_write_through: bool,
    /// RESIN_IN_CHUNK_PREFILL_CHECKPOINT=1: reserve the latest aligned state checkpoint strictly inside a prefill step
    /// (for runners that emit interior state checkpoints in-chunk without tail-splitting the prompt).
    pub(crate) in_chunk_prefill_checkpoints: bool,
}

fn single_block_demands(group_count: usize, target_group: usize) -> Vec<GroupDemand> {
    (0..group_count)
        .map(|index| GroupDemand::new(GroupId::new(index as u32), usize::from(index == target_group)))
        .collect()
}

/// Whether a conversation's older turns are evicted before other conversations'
/// snapshots (`RESIN_STACK_TURN_EVICTION=1`; off: plain recency order).
fn evicts_older_turns_first() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("RESIN_STACK_TURN_EVICTION").is_ok_and(|value| value == "1"))
}

struct ContextPlan {
    demands: Vec<GroupDemand>,
    replacements: Vec<Vec<usize>>,
    /// Per group, a replaced page that holds positions the request already wrote: (page index, logical block, written
    /// positions). Replacing it with a fresh page would lose them (`CachePoolError::LiveBlockCopy`).
    live: Vec<Vec<(usize, u32, u32)>>,
}

#[derive(Debug)]
struct BoundaryRestore {
    group_index: usize,
    page_index: usize,
    owner: RequestPages,
    pending: bool,
}

#[derive(Debug)]
struct StateResources {
    pending: bool,
    restore: Option<RequestPages>,
    snapshots: Vec<StateSnapshotReservation>,
}

impl StateResources {
    fn new(restore: Option<RequestPages>) -> Self {
        Self {
            pending: true,
            restore,
            snapshots: Vec::new(),
        }
    }
}

#[derive(Debug)]
struct StateSnapshotReservation {
    id: u64,
    prefix_length: u32,
    /// Every persistent write allowed by the frozen lease, including rejected
    /// speculative rows. A WINDOW ring cannot publish an older checkpoint
    /// after this envelope has reused its physical pages.
    history_write_end: u32,
    owner: RequestPages,
    ready: bool,
    /// Reserved by a prefill step that does not sample: inside the prompt.
    prompt_interior: bool,
}

impl PagedKvResources {
    pub fn new(layout: KvLayout) -> Result<Self, CachePoolError> {
        Self::configured(layout, None)
    }

    pub fn with_prefix_cache(layout: KvLayout) -> Result<Self, CachePoolError> {
        let alignment = prefix_alignment(&layout)?;
        Self::configured(layout, Some(alignment))
    }

    fn configured(layout: KvLayout, prefix_alignment: Option<u32>) -> Result<Self, CachePoolError> {
        let pool = CachePool::new(
            layout.parent_capacity().get(),
            &layout.packings().collect::<Vec<_>>(),
        )?;
        let prefix_cache = prefix_alignment.map(PrefixCache::new);
        let state_groups: Vec<_> = layout
            .groups()
            .iter()
            .map(|group| group.is_recurrent())
            .collect();
        let state_demands = if state_groups.iter().any(|&state| state) {
            state_groups
                .iter()
                .enumerate()
                .map(|(index, &state)| {
                    GroupDemand::new(GroupId::new(index as u32), usize::from(state))
                })
                .collect()
        } else {
            Vec::new()
        };
        let boundary_groups: Vec<_> = layout
            .groups()
            .iter()
            .enumerate()
            .filter_map(|(index, group)| group.private_boundary_block().then_some(index))
            .collect();
        Ok(Self {
            layout,
            pool,
            prefix_cache,
            storage: None,
            storage_failures: 0,
            jobs: Vec::new(),
            prefix_reclaimed_blocks: 0,
            prefix_reclaimed_slabs: 0,
            batch_active: false,
            state_resources: HashMap::new(),
            boundary_restores: HashMap::new(),
            state_groups,
            state_demands,
            boundary_groups,
            last_snapshot_id: 0,
            checkpoint_interval: 0,
            latest_prefixes: HashMap::new(),
            prompt_boundaries: HashMap::new(),
            live_block_copies: std::sync::atomic::AtomicU64::new(0),
            live_block_evictions: 0,
            state_checkpoints_window_only: 0,
            state_checkpoints_published: 0,
            state_checkpoints_dropped_ring: 0,
            state_checkpoints_dropped_window: 0,
            resumed: HashMap::new(),
            defer_loads: false,
            eviction_hints: false,
            boundary_write_through: std::env::var("RESIN_PROMPT_BOUNDARY_WRITE_THROUGH")
                .is_ok_and(|value| value == "1"),
            in_chunk_prefill_checkpoints: false,
        })
    }

    pub(crate) fn set_prefix_cache_policy(
        &mut self,
        state_tracking_interval: u32,
        checkpoint_interval: u32,
    ) -> Result<(), CachePoolError> {
        if self.prefix_cache.is_some() {
            let mut alignment = prefix_alignment(&self.layout)?;
            if !self.state_demands.is_empty() {
                alignment = lcm(alignment, state_tracking_interval)?;
            }
            self.checkpoint_interval = if checkpoint_interval == 0 {
                0
            } else {
                lcm(alignment, checkpoint_interval)?
            };
            self.prefix_cache = Some(PrefixCache::new(alignment));
        }
        Ok(())
    }

    pub(crate) const fn checkpoint_interval(&self) -> u32 {
        self.checkpoint_interval
    }

    pub(crate) fn observe_prompt(&mut self, request: u64, key: &PrefixKey<'_>) -> u32 {
        let maximum = key
            .len()
            .saturating_sub(self.layout.replay_suffix_tokens().max(1) as usize);
        self.prefix_cache
            .as_mut()
            .map_or(0, |cache| cache.observe(request, &key.prefix(maximum)))
    }

    pub(crate) fn retain_request_prefix(
        &mut self,
        request: u64,
        key: &PrefixKey<'_>,
    ) -> Result<(), CachePoolError> {
        if let Some(&(hash, length)) = self.latest_prefixes.get(&request)
            && let Some(mut cache) = self.prefix_cache.take()
        {
            // A snapshot restored from storage is not offered back to it.
            let result = if cache.retain(hash)
                && !cache.is_stored(hash)
                && let Some(pages) = cache.peek(hash)
            {
                self.store_prefix(pages, &key.prefix(length as usize), false)
            } else {
                Ok(())
            };
            self.prefix_cache = Some(cache);
            result?;
        }
        Ok(())
    }

    pub const fn pool(&self) -> &CachePool {
        &self.pool
    }

    pub fn parent_capacity(&self) -> u32 {
        self.layout.parent_capacity().get()
    }

    pub(crate) fn storage_pending(&self) -> bool {
        !self.jobs.is_empty()
    }

    pub(crate) fn start_storage(&mut self, request: u64, key: &PrefixKey<'_>) -> bool {
        let Some((storage, limit, _)) = &mut self.storage else {
            return false;
        };
        if self.jobs.len() >= limit.get() {
            return false;
        }
        let maximum = key
            .len()
            .saturating_sub(self.layout.replay_suffix_tokens().max(1) as usize);
        let alignment = self.prefix_cache.as_ref().unwrap().alignment();
        if maximum < alignment as usize {
            return false;
        }
        let operation = storage.lookup(&key.prefix(maximum), alignment);
        self.jobs
            .push((operation, request, key.prefix(maximum).into_owned(), None));
        true
    }

    /// Retire finished operations. A provider failure retires its operation
    /// like a miss and is counted; the first failure is returned once every
    /// finished operation has been retired. Without a tier (detached after a
    /// failure), outstanding operations still retire and a finished lookup misses.
    pub(crate) fn poll_storage(
        &mut self,
        wait: bool,
        mut ready: impl FnMut(u64, u32, Option<RequestPages>) -> Option<RequestPages>,
    ) -> Result<(), PagedKvError> {
        let mut failure = None;
        let mut index = 0;
        while index < self.jobs.len() {
            let Some(result) = self.jobs[index].0.poll(wait) else {
                if wait {
                    return Err(CachePoolError::AccessConflict.into());
                }
                index += 1;
                continue;
            };
            let result = match result {
                Ok(result) => result,
                Err(error) => {
                    self.storage_failures += 1;
                    failure.get_or_insert(error);
                    0
                }
            };
            let (operation, request, mut key, pages) = self.jobs.swap_remove(index);
            if let Some(pages) = pages {
                let count = u32::from(request != 0 && result != 0) * key.len() as u32;
                if count != 0 {
                    self.finish_state_initialization([request]);
                }
                if let Some(pages) = ready(request, count, Some(pages)) {
                    self.pool.retire_request(pages).map_err(|f| f.error)?;
                }
            } else {
                if wait
                    || result == 0
                    || self.storage.is_none()
                    || result as usize > key.len()
                    || !result.is_multiple_of(self.prefix_alignment().unwrap())
                {
                    let _ = ready(request, 0, None);
                    continue;
                }
                if self.defer_loads {
                    // a reference only: no pages are held for it until admission loads it
                    let _ = ready(request, result, None);
                    continue;
                }
                key.truncate(result as usize);
                let demands = self.demands(result);
                let Ok(pages) = self
                    .pool
                    .allocate_request(SequenceId::new(request), &demands)
                else {
                    if self.evict_one_prefix()? {
                        self.jobs.push((operation, request, key, None));
                    } else {
                        let _ = ready(request, 0, None);
                    }
                    continue;
                };
                let tables = pages
                    .groups()
                    .iter()
                    .map(|g| g.pages().iter().map(|p| p.handle()).collect())
                    .collect();
                let groups = self.storage_groups(result, tables)?;
                let (storage, _, _) = self.storage.as_mut().unwrap();
                let operation = storage.transfer(&key, &groups, true);
                self.jobs.push((operation, request, key, Some(pages)));
            }
        }
        failure.map_or(Ok(()), |error| Err(PagedKvError::Storage(error)))
    }

    /// Start loading `length` tokens of `key` from prefix storage for `request` (RESIN_RESTORE_AT_ADMIT: at its
    /// admission): its pages are allocated now, evicting device prefixes for room; the result arrives through
    /// `poll_storage` like a submission's load. False, with nothing held, when there is no tier or no room.
    pub(crate) fn begin_load(
        &mut self,
        request: u64,
        key: &PrefixKey<'_>,
        length: u32,
    ) -> Result<bool, PagedKvError> {
        if self.storage.is_none() || length == 0 || length as usize > key.len() {
            return Ok(false);
        }
        let key = key.prefix(length as usize).into_owned();
        let demands = self.demands(length);
        let pages = loop {
            match self.pool.allocate_request(SequenceId::new(request), &demands) {
                Ok(pages) => break pages,
                Err(CachePoolError::InsufficientCapacity { .. }) => {
                    if !self.evict_one_prefix()? {
                        return Ok(false);
                    }
                }
                Err(error) => return Err(error.into()),
            }
        };
        let tables = pages
            .groups()
            .iter()
            .map(|g| g.pages().iter().map(|p| p.handle()).collect())
            .collect();
        let groups = self.storage_groups(length, tables)?;
        let (storage, _, _) = self.storage.as_mut().unwrap();
        let operation = storage.transfer(&key, &groups, true);
        self.jobs.push((operation, request, key, Some(pages)));
        Ok(true)
    }

    fn store_prefix(
        &mut self,
        pages: &CachedPages,
        key: &PrefixKey<'_>,
        reused: bool,
    ) -> Result<(), CachePoolError> {
        if self.storage.as_ref().is_some_and(|(_, limit, policy)| {
            self.jobs.len() < limit.get()
                && reused == (*policy == PrefixStoragePolicy::WriteThroughSelective)
        }) {
            let tables = pages
                .groups()
                .iter()
                .map(|group| {
                    let mut table = group.pages_rev().map(|p| p.handle()).collect::<Vec<_>>();
                    table.reverse();
                    table
                })
                .collect();
            let mut groups = self.storage_groups(key.len() as u32, tables)?;
            let mut keep = Vec::with_capacity(groups.len());
            for (layout, (first, addresses)) in self.layout.groups().iter().zip(&mut groups) {
                let mut mask = vec![true; addresses.len()];
                if !layout.is_recurrent()
                    && let Some(read) = layout.read_window_tokens()
                    && Some(read) != layout.retention().window_tokens()
                {
                    let live_first =
                        (key.len() as u32).saturating_sub(read.get()) / layout.block_tokens();
                    let count = mask.len();
                    for logical in *first..live_first {
                        mask[logical as usize % count] = false;
                    }
                    addresses.drain(..(live_first - *first) as usize);
                    *first = live_first;
                }
                keep.push(mask);
            }
            let mut source = self
                .pool
                .allocate_request(SequenceId::new(u64::MAX), &self.demands(0))?;
            if let Err(error) = self
                .pool
                .attach_shared_prefix(&mut source, pages)
                .and_then(|()| self.pool.retain_shared_request_pages(&mut source, &keep))
            {
                self.pool.retire_request(source).map_err(|f| f.error)?;
                return Err(error);
            }
            if let Some((storage, _, _)) = &mut self.storage {
                let operation = storage.transfer(key, &groups, false);
                self.jobs
                    .push((operation, 0, PrefixKey::new(&[], &[]), Some(source)));
            }
        }
        Ok(())
    }

    fn storage_groups(
        &self,
        length: u32,
        tables: Vec<Vec<PageHandle>>,
    ) -> Result<Vec<PrefixStorageGroup>, CachePoolError> {
        let mut groups = Vec::new();
        for (group, table) in self.layout.groups().iter().zip(tables) {
            let (first, count) = group.active_blocks(length);
            let mut addresses = table
                .into_iter()
                .map(|page| self.pool.physical_address(page))
                .collect::<Result<Vec<_>, _>>()?;
            addresses.rotate_left(first as usize % count as usize);
            groups.push((first, addresses));
        }
        Ok(groups)
    }

    /// Collect a bounded-cadence snapshot, scanning physical block metadata.
    /// No GPU synchronization or token-history traversal is needed.
    pub fn metrics(&self) -> CacheMetrics {
        let groups = self
            .layout
            .groups()
            .iter()
            .zip(self.pool.group_occupancy())
            .enumerate()
            .map(|(group, (layout, occupancy))| {
                let pool = if layout.is_recurrent() {
                    "recurrent"
                } else if layout.retention().window_tokens().is_some() {
                    "swa"
                } else {
                    "kv"
                };
                let block_tokens = layout.block_tokens().get();
                CacheGroupMetrics {
                    group: group as u32,
                    pool,
                    block_tokens,
                    blocks_per_slab: layout.blocks_per_slab().get(),
                    occupied_slabs: occupancy.occupied_slabs,
                    reclaimable_slabs: occupancy.reclaimable_slabs,
                    occupied_blocks: occupancy.occupied_blocks,
                    cached_blocks: occupancy.cached_blocks,
                    reclaimable_blocks: occupancy.reclaimable_blocks,
                    pinned_blocks: occupancy.pinned_blocks,
                    free_blocks: occupancy.free_blocks,
                    occupied_tokens: (!layout.is_recurrent())
                        .then_some(occupancy.occupied_blocks * u64::from(block_tokens)),
                    reclaimable_tokens: (!layout.is_recurrent())
                        .then_some(occupancy.reclaimable_blocks * u64::from(block_tokens)),
                }
            })
            .collect::<Vec<_>>();
        let free_slabs = self.pool.free_parent_count() as u32;
        CacheMetrics {
            capacity_slabs: self.parent_capacity(),
            free_slabs,
            occupied_slabs: self.parent_capacity() - free_slabs,
            reclaimable_slabs: groups.iter().map(|group| group.reclaimable_slabs).sum(),
            groups,
            prefix: self.prefix_metrics(),
            storage_pending: self.jobs.len() as u64,
            storage_store_blocks: self.storage_held_blocks(true),
            storage_load_blocks: self.storage_held_blocks(false),
        }
    }

    fn storage_held_blocks(&self, store: bool) -> u64 {
        self.jobs
            .iter()
            .filter(|(_, request, _, _)| (*request == 0) == store)
            .filter_map(|(_, _, _, pages)| pages.as_ref())
            .map(|pages| pages.groups().iter().map(|group| group.pages().len() as u64).sum::<u64>())
            .sum()
    }

    /// A batch must preserve the earliest query's read window while writing
    /// every scheduled token (including speculative lookahead).
    pub fn max_write_tokens(&self) -> Option<NonZeroU32> {
        self.layout
            .groups()
            .iter()
            .copied()
            .filter_map(KvGroupLayout::max_write_tokens)
            .min()
    }

    fn validate_write_span(&self, token_start: u32, context: u32) -> Result<(), CachePoolError> {
        let requested = context
            .checked_sub(token_start)
            .ok_or(CachePoolError::DemandOverflow)?;
        if let Some(maximum) = self.max_write_tokens()
            && requested > maximum.get()
        {
            return Err(CachePoolError::InvalidWriteSpan {
                requested,
                maximum: maximum.get(),
            });
        }
        Ok(())
    }

    pub fn attach(
        &mut self,
        request_id: RequestId,
        maximum_context: u32,
    ) -> Result<RequestPages, CachePoolError> {
        let demands = self.demands(maximum_context);
        let state = self
            .pool
            .allocate_request(SequenceId::new(request_id.get()), &demands)?;
        if !self.state_demands.is_empty() {
            self.state_resources
                .insert(request_id.get(), StateResources::new(None));
        }
        Ok(state)
    }

    /// Plan growth and writable slots together, using the post-growth ring size.
    fn context_plan(
        &self,
        state: &RequestPages,
        start: u32,
        context: u32,
    ) -> Result<ContextPlan, CachePoolError> {
        self.validate_write_span(start, context)?;
        let mut demands = Vec::with_capacity(self.layout.groups().len());
        let mut replacements = Vec::with_capacity(self.layout.groups().len());
        let mut live = Vec::with_capacity(self.layout.groups().len());
        for (index, (group, table)) in self
            .layout
            .groups()
            .iter()
            .copied()
            .zip(state.groups())
            .enumerate()
        {
            // Wide leases may leave idle spare pages; owner growth never shrinks.
            let page_count = (group.active_blocks(context).1 as usize).max(table.pages().len());
            demands.push(GroupDemand::new(GroupId::new(index as u32), page_count));
            let first = start / group.block_tokens();
            // A cyclic table is visited at most once, even for long prefills.
            let count = context
                .div_ceil(group.block_tokens().get())
                .saturating_sub(first)
                .min(page_count as u32);
            let mut indices = Vec::new();
            let mut written = Vec::new();
            for logical in first..first + count {
                let address =
                    page_index(group, page_count, logical).ok_or(CachePoolError::StaleHandle)?;
                if table
                    .pages()
                    .get(address)
                    .is_some_and(|page| !page.is_writable())
                {
                    if group.retention() == KvRetention::FullContext && !group.is_recurrent() {
                        return Err(CachePoolError::PageNotWritable);
                    }
                    indices.push(address);
                    // The write starts inside this block: the request already wrote its earlier positions there.
                    let partial = start % group.block_tokens().get();
                    if !group.is_recurrent() && logical == first && partial != 0 {
                        written.push((address, logical, partial));
                    }
                }
            }
            indices.sort_unstable();
            indices.dedup();
            replacements.push(indices);
            live.push(written);
        }
        Ok(ContextPlan {
            demands,
            replacements,
            live,
        })
    }

    fn allocate_with_eviction(
        &mut self,
        mut allocate: impl FnMut(&mut CachePool) -> Result<(), CachePoolError>,
    ) -> Result<(), CachePoolError> {
        loop {
            match allocate(&mut self.pool) {
                Err(error @ CachePoolError::InsufficientCapacity { .. }) => {
                    if !self.evict_one_prefix()? {
                        return Err(error);
                    }
                }
                result => return result,
            }
        }
    }

    /// Grow one request just enough to address `context` tokens.
    pub fn ensure_context(
        &mut self,
        state: &mut RequestPages,
        token_start: u32,
        context: u32,
    ) -> Result<(), CachePoolError> {
        let plan = self.context_plan(state, token_start, context)?;
        self.allocate_with_eviction(|pool| pool.grow_request(state, &plan.demands))?;
        if plan.replacements.iter().all(Vec::is_empty) {
            return Ok(());
        }
        self.check_live_copies(state, &plan.live)?;
        self.allocate_with_eviction(|pool| pool.replace_shared_pages(state, &plan.replacements))
    }

    /// Copy-on-write of a page the request has already written part of loses those positions (no runner copies a
    /// replaced page). A page whose only other holder was evicted regains write permission in place and is fine.
    fn check_live_copies(
        &mut self,
        state: &RequestPages,
        live: &[Vec<(usize, u32, u32)>],
    ) -> Result<(), CachePoolError> {
        self.guard_live_copies(state, live, cfg!(debug_assertions))
    }

    /// `strict` (debug builds, tests): a written page about to be copied on write is `CachePoolError::LiveBlockCopy`.
    /// Otherwise (release builds) the cached snapshots holding it are evicted first, so it regains write permission in
    /// place and nothing is lost (`live_block_evictions`); only a page another live request also holds is still
    /// replaced, and counted (`live_block_copies`).
    fn guard_live_copies(
        &mut self,
        state: &RequestPages,
        live: &[Vec<(usize, u32, u32)>],
        strict: bool,
    ) -> Result<(), CachePoolError> {
        for (group, (table, pages)) in state.groups().iter().zip(live).enumerate() {
            for &(index, logical, written) in pages {
                let page = &table.pages()[index];
                if !self.pool.copy_required(page)? {
                    continue;
                }
                if strict {
                    return Err(CachePoolError::LiveBlockCopy {
                        group: group as u32,
                        logical,
                        written,
                    });
                }
                let handle = page.handle();
                if let Some(cache) = &mut self.prefix_cache {
                    for snapshot in cache.evict_where(|snapshot| snapshot.holds(handle)) {
                        self.pool.retire_cached_prefix(snapshot)?;
                        self.live_block_evictions += 1;
                    }
                }
                if self.pool.copy_required(page)? {
                    self.live_block_copies
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }
        }
        Ok(())
    }

    /// How many times copy-on-write replaced a page holding written positions (release builds; see
    /// `CachePoolError::LiveBlockCopy`). Zero unless a path still freezes a page the request is writing.
    pub fn live_block_copies(&self) -> u64 {
        self.live_block_copies
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Check optional cohort growth/COW before changing any request. Prefix
    /// eviction is deliberately excluded: overlap is optional under pressure.
    pub(crate) fn can_ensure_contexts(
        &self,
        requests: &[(&RequestPages, u32, u32)],
    ) -> Result<bool, CachePoolError> {
        let mut allocations = Vec::with_capacity(requests.len());
        for &(state, start, context) in requests {
            let plan = self.context_plan(state, start, context)?;
            let mut additions = Vec::with_capacity(plan.demands.len());
            for ((table, demand), indices) in state
                .groups()
                .iter()
                .zip(plan.demands)
                .zip(plan.replacements)
            {
                let mut extra = demand.blocks() - table.pages().len();
                for index in indices {
                    extra += usize::from(self.pool.copy_required(&table.pages()[index])?);
                }
                additions.push(GroupDemand::new(table.group(), extra));
            }
            allocations.push((state, additions));
        }
        self.pool.can_allocate_request_pages(&allocations)
    }

    /// Attach the longest aligned cached prefix and return its resident token
    /// count. A miss leaves the empty request untouched.
    /// The tokens `restore_prefix` would restore for `key` from the device
    /// cache, without restoring them or counting a hit or a miss.
    pub fn peek_prefix(&self, key: &PrefixKey<'_>) -> u32 {
        let maximum = key
            .len()
            .saturating_sub(self.layout.replay_suffix_tokens() as usize);
        self.prefix_cache
            .as_ref()
            .map_or(0, |cache| cache.match_len(key, maximum))
    }

    /// Whether a prefix storage tier is attached.
    pub(crate) fn has_storage(&self) -> bool {
        self.storage.is_some()
    }

    pub fn restore_prefix(
        &mut self,
        state: &mut RequestPages,
        key: &PrefixKey<'_>,
    ) -> Result<u32, CachePoolError> {
        let Some(mut cache) = self.prefix_cache.take() else {
            return Ok(0);
        };
        let restored = self.restore_from_cache(&mut cache, state, key);
        self.prefix_cache = Some(cache);
        restored
    }

    fn restore_from_cache(
        &mut self,
        cache: &mut PrefixCache<CachedPages>,
        state: &mut RequestPages,
        key: &PrefixKey<'_>,
    ) -> Result<u32, CachePoolError> {
        let maximum = key
            .len()
            .saturating_sub(self.layout.replay_suffix_tokens() as usize);
        let pool = &mut self.pool;
        let Some((length, snapshot)) = cache.find(key, maximum) else {
            return Ok(0);
        };
        let mut private = if !self.state_demands.is_empty() {
            // Allocate the private destination before attaching any immutable
            // source pages. Capacity pressure is a cache miss, leaving the
            // request empty and eligible for ordinary fresh prefill.
            match pool.allocate_request(state.sequence(), &self.state_demands) {
                Ok(pages) => Some(pages),
                Err(CachePoolError::InsufficientCapacity { .. }) => return Ok(0),
                Err(error) => return Err(error),
            }
        } else {
            None
        };
        let group_count = self.layout.groups().len();
        let mut boundary_owners = Vec::with_capacity(self.boundary_groups.len());
        for &group_index in &self.boundary_groups {
            let demands = single_block_demands(group_count, group_index);
            match pool.allocate_request(state.sequence(), &demands) {
                Ok(owner) => boundary_owners.push((group_index, owner)),
                Err(CachePoolError::InsufficientCapacity { .. }) => {
                    if let Some(private) = private.take() {
                        pool.retire_request(private)
                            .map_err(|failure| failure.error)?;
                    }
                    for (_, owner) in boundary_owners {
                        pool.retire_request(owner)
                            .map_err(|failure| failure.error)?;
                    }
                    return Ok(0);
                }
                Err(error) => {
                    if let Some(private) = private.take() {
                        let _ = pool.retire_request(private);
                    }
                    for (_, owner) in boundary_owners {
                        let _ = pool.retire_request(owner);
                    }
                    return Err(error);
                }
            }
        }
        if let Err(error) = pool.attach_shared_prefix(state, snapshot) {
            if let Some(private) = private.take() {
                pool.retire_request(private)
                    .map_err(|failure| failure.error)?;
            }
            for (_, owner) in boundary_owners {
                pool.retire_request(owner)
                    .map_err(|failure| failure.error)?;
            }
            return Err(error);
        }
        let mut restore_owner = if let Some(mut restore) = private {
            if let Err(error) =
                pool.exchange_state_restore_pages(state, &mut restore, &self.state_groups)
            {
                pool.clear_request(state)?;
                pool.retire_request(restore)
                    .map_err(|failure| failure.error)?;
                for (_, owner) in boundary_owners {
                    pool.retire_request(owner)
                        .map_err(|failure| failure.error)?;
                }
                return Err(error);
            }
            Some(restore)
        } else {
            None
        };
        if !boundary_owners.is_empty() {
            let mut restores: Vec<BoundaryRestore> = Vec::with_capacity(boundary_owners.len());
            let mut iter = boundary_owners.into_iter();
            while let Some((group_index, mut owner)) = iter.next() {
                let block_tokens = self.layout.groups()[group_index].block_tokens().get();
                let page_index = ((length - 1) / block_tokens) as usize;
                if let Err(error) =
                    pool.exchange_boundary_restore_page(state, &mut owner, group_index, page_index)
                {
                    let _ = pool.clear_request(state);
                    if let Some(restore) = restore_owner.take() {
                        let _ = pool.retire_request(restore);
                    }
                    let _ = pool.retire_request(owner);
                    for entry in restores {
                        let _ = pool.retire_request(entry.owner);
                    }
                    for (_, remaining) in iter {
                        let _ = pool.retire_request(remaining);
                    }
                    return Err(error);
                }
                restores.push(BoundaryRestore {
                    group_index,
                    page_index,
                    owner,
                    pending: true,
                });
            }
            self.boundary_restores
                .entry(state.sequence().get())
                .or_default()
                .extend(restores);
        }
        if let Some(restore) = restore_owner {
            self.state_resources
                .insert(state.sequence().get(), StateResources::new(Some(restore)));
        }
        // The matched immutable snapshot also holds STATE before its private
        // restore. Optional backup failure must not reject a successful hit.
        let _ = self.store_prefix(snapshot, &key.prefix(length as usize), true);
        let resumed = key.prefix(length as usize).hash(cache.alignment() as usize);
        self.latest_prefixes
            .insert(state.sequence().get(), (resumed, length));
        self.resumed.insert(state.sequence().get(), resumed);
        Ok(length)
    }

    /// Publish a completed aligned resident boundary. Returns false when the
    /// current progress cannot form a safe block-complete snapshot.
    pub fn publish_prefix(
        &mut self,
        state: &mut RequestPages,
        key: &PrefixKey<'_>,
        resident_tokens: u32,
    ) -> Result<bool, CachePoolError> {
        self.publish(state, key, resident_tokens, false, false)
    }

    /// Publish a checkpoint restored from prefix storage, like a computed one.
    /// Its entry is marked as stored, so neither publication nor the request's
    /// retirement offers storage the objects it was just loaded from.
    pub(crate) fn publish_restored_prefix(
        &mut self,
        state: &mut RequestPages,
        key: &PrefixKey<'_>,
        restored_tokens: u32,
    ) -> Result<bool, CachePoolError> {
        self.publish(state, key, restored_tokens, true, false)
    }

    fn publish(
        &mut self,
        state: &mut RequestPages,
        key: &PrefixKey<'_>,
        resident_tokens: u32,
        stored: bool,
        prompt_interior: bool,
    ) -> Result<bool, CachePoolError> {
        if !self.state_demands.is_empty() {
            // Live state is never frozen in place. Only an authenticated,
            // separately materialized state snapshot may publish this prefix.
            return Ok(false);
        }
        let Some(cache) = &self.prefix_cache else {
            return Ok(false);
        };
        let length = resident_tokens as usize;
        if length == 0 || length > key.len() || !resident_tokens.is_multiple_of(cache.alignment()) {
            return Ok(false);
        }
        let demands = self.demands(resident_tokens);
        let needs_boundary = (prompt_interior || stored) && !self.boundary_groups.is_empty();
        let boundary_owners = if needs_boundary {
            match self.allocate_boundary_owners(state.sequence())? {
                Some(owners) => owners,
                None => return Ok(false),
            }
        } else {
            Vec::new()
        };
        let pages = match self.pool.share_request_prefix(state, &demands) {
            Ok(pages) => pages,
            Err(error) => {
                for (_, owner) in boundary_owners {
                    let _ = self.pool.retire_request(owner);
                }
                return Err(error);
            }
        };
        if let Err(error) = self.cache_prefix(
            state.sequence().get(),
            pages,
            &key.prefix(length),
            stored,
            prompt_interior,
        ) {
            for (_, owner) in boundary_owners {
                let _ = self.pool.retire_request(owner);
            }
            return Err(error);
        }
        if !boundary_owners.is_empty() {
            self.attach_boundary_restores(state, resident_tokens, boundary_owners)?;
        }
        Ok(true)
    }

    fn cache_prefix(
        &mut self,
        request: u64,
        pages: CachedPages,
        key: &PrefixKey<'_>,
        stored: bool,
        prompt_interior: bool,
    ) -> Result<(), CachePoolError> {
        let cache = self
            .prefix_cache
            .as_ref()
            .ok_or(CachePoolError::StaleHandle)?;
        let hash = key.hash(cache.alignment() as usize);
        let full_history = self.state_demands.is_empty()
            && self
                .layout
                .groups()
                .iter()
                .all(|group| group.retention() == KvRetention::FullContext);
        let retain = full_history
            || cache.is_shared(key)
            || (self.checkpoint_interval != 0
                && key.len().is_multiple_of(self.checkpoint_interval as usize));
        if retain && !stored {
            self.store_prefix(&pages, key, false)?;
        }
        let cache = self.prefix_cache.as_mut().unwrap();
        let replaced = cache.insert_with_retention(key, pages, retain);
        if stored {
            cache.mark_stored(hash);
        }
        if let Some(replaced) = replaced {
            self.pool.retire_cached_prefix(replaced)?;
        }
        if evicts_older_turns_first()
            && let Some(&parent) = self.resumed.get(&request)
        {
            cache.continue_from(hash, parent);
        }
        // Inside the prompt the newest interior snapshot replaces the last (a chunk end gives way to a later one);
        // once the prompt has ended, its last interior snapshot is the prompt boundary and is kept.
        let boundary = if prompt_interior {
            self.prompt_boundaries.insert(request, hash);
            None
        } else {
            self.prompt_boundaries.remove(&request)
        };
        let mut offer = None;
        if let Some((previous, length)) = self
            .latest_prefixes
            .insert(request, (hash, key.len() as u32))
            && previous != hash
            && !self
                .latest_prefixes
                .values()
                .any(|&(head, _)| head == previous)
        {
            if boundary == Some(previous) {
                if self.boundary_write_through {
                    // The next turn of a conversation resumes here (its prompt re-renders the reply), so the boundary
                    // keeps normal recency and is stored now, not only after a hit.
                    if cache.retain(previous) && !cache.is_stored(previous) {
                        offer = Some((previous, length));
                    }
                } else {
                    cache.retain_evicting_first(previous);
                }
            } else if let Some(previous) = cache.remove_transient(previous) {
                self.pool.retire_cached_prefix(previous)?;
            }
        }
        if let Some((boundary, length)) = offer
            && let Some(cache) = self.prefix_cache.take()
        {
            let result = cache.peek(boundary).map_or(Ok(()), |pages| {
                self.store_prefix(pages, &key.prefix(length as usize), false)
            });
            self.prefix_cache = Some(cache);
            result?;
        }
        Ok(())
    }

    pub fn evict_one_prefix(&mut self) -> Result<bool, CachePoolError> {
        let Some((hash, snapshot, offered)) = self
            .prefix_cache
            .as_mut()
            .and_then(PrefixCache::evict_lru_hashed)
        else {
            return Ok(false);
        };
        let occupied = self.pool.occupied_block_count();
        let free = self.pool.free_parent_count();
        self.pool.retire_cached_prefix(snapshot)?;
        self.prefix_reclaimed_blocks = self
            .prefix_reclaimed_blocks
            .saturating_add((occupied - self.pool.occupied_block_count()) as u64);
        self.prefix_reclaimed_slabs = self
            .prefix_reclaimed_slabs
            .saturating_add((self.pool.free_parent_count() - free) as u64);
        if self.eviction_hints
            && offered
            && let Some((storage, _, _)) = &mut self.storage
        {
            // RESIN_HOST_TIER_EVICTION_HINT: the tier's copy is now the only one
            storage.evicted(hash.0 != 0, &hash.1);
        }
        Ok(true)
    }

    pub fn clear_prefix_cache(&mut self) -> Result<(), CachePoolError> {
        while self.evict_one_prefix()? {}
        self.pool.release_unused_placeholders();
        self.latest_prefixes.clear();
        self.prompt_boundaries.clear();
        self.resumed.clear();
        Ok(())
    }

    pub fn prefix_metrics(&self) -> Option<PrefixCacheMetrics> {
        self.prefix_cache.as_ref().map(|cache| PrefixCacheMetrics {
            entries: cache.len() as u64,
            hits: cache.hits(),
            misses: cache.misses(),
            evictions: cache.evictions(),
            reclaimed_blocks: self.prefix_reclaimed_blocks,
            reclaimed_slabs: self.prefix_reclaimed_slabs,
            storage_failures: self.storage_failures,
            state_checkpoints_published: self.state_checkpoints_published,
            state_checkpoints_dropped_ring: self.state_checkpoints_dropped_ring,
            state_checkpoints_dropped_window: self.state_checkpoints_dropped_window,
            live_block_copies: self.live_block_copies(),
            live_block_evictions: self.live_block_evictions,
            state_checkpoints_window_only: self.state_checkpoints_window_only,
        })
    }

    pub fn prefix_alignment(&self) -> Option<u32> {
        self.prefix_cache.as_ref().map(PrefixCache::alignment)
    }

    /// Idle physical ownership is reclaimable even before any logical progress.
    pub(crate) fn reclaimable(&self, state: &RequestPages) -> bool {
        state.groups().iter().any(|group| !group.pages().is_empty())
            && self.pool.validate_request_idle(state).is_ok()
    }

    /// Drop resident KV while retaining the request's allocator identity.
    pub fn reset(&mut self, state: &mut RequestPages) -> Result<(), CachePoolError> {
        self.pool.validate_request_idle(state)?;
        self.retire_state_auxiliary(state.sequence().get())?;
        if !self.state_demands.is_empty() {
            self.state_resources
                .insert(state.sequence().get(), StateResources::new(None));
        }
        self.pool.clear_request(state)
    }

    /// Accumulate admission demand, crediting only pages physically shared by
    /// the selected requests. Merely equal token prefixes receive no credit.
    pub(crate) fn admission_estimate(&self) -> AdmissionEstimate<'_> {
        AdmissionEstimate {
            layout: &self.layout,
            blocks: vec![0; self.layout.groups().len()],
            occupied_parents: vec![HashSet::new(); self.layout.groups().len()],
            shared: HashSet::new(),
        }
    }

    pub fn retire(&mut self, state: RequestPages) -> Result<(), RetireRequestFailure> {
        if let Err(error) = self
            .pool
            .validate_request(&state)
            .and_then(|()| self.retire_state_auxiliary(state.sequence().get()))
        {
            return Err(RetireRequestFailure {
                error,
                request: state,
            });
        }
        if let Some(cache) = &mut self.prefix_cache {
            if let Some((hash, _)) = self.latest_prefixes.remove(&state.sequence().get()) {
                cache.retain(hash);
            }
            self.prompt_boundaries.remove(&state.sequence().get());
            self.resumed.remove(&state.sequence().get());
            cache.finish_request(state.sequence().get());
        }
        self.pool.retire_request(state)
    }

    fn allocate_boundary_owners(
        &mut self,
        sequence: SequenceId,
    ) -> Result<Option<Vec<(usize, RequestPages)>>, CachePoolError> {
        let mut owners = Vec::with_capacity(self.boundary_groups.len());
        let group_count = self.layout.groups().len();
        let groups = self.boundary_groups.clone();
        for group_index in groups {
            let demands = single_block_demands(group_count, group_index);
            let mut allocated = None;
            match self.allocate_with_eviction(|pool| {
                allocated = Some(pool.allocate_request(sequence, &demands)?);
                Ok(())
            }) {
                Ok(()) => owners.push((group_index, allocated.unwrap())),
                Err(CachePoolError::InsufficientCapacity { .. }) => {
                    for (_, owner) in owners {
                        self.pool
                            .retire_request(owner)
                            .map_err(|failure| failure.error)?;
                    }
                    return Ok(None);
                }
                Err(error) => {
                    for (_, owner) in owners {
                        let _ = self.pool.retire_request(owner);
                    }
                    return Err(error);
                }
            }
        }
        Ok(Some(owners))
    }

    fn attach_boundary_restores(
        &mut self,
        state: &mut RequestPages,
        prefix_length: u32,
        owners: Vec<(usize, RequestPages)>,
    ) -> Result<(), CachePoolError> {
        // Validate every group/page precondition up front so failure leaves `state`
        // untouched and retires every allocated owner cleanly.
        let mut seen_groups = HashSet::with_capacity(owners.len());
        let mut indices = Vec::with_capacity(owners.len());
        for (group_index, owner) in &owners {
            let valid = self
                .layout
                .groups()
                .get(*group_index)
                .ok_or(CachePoolError::StaleHandle)
                .and_then(|group| {
                    if !seen_groups.insert(*group_index) {
                        return Err(CachePoolError::StaleHandle);
                    }
                    let page_index = ((prefix_length - 1) / group.block_tokens().get()) as usize;
                    self.pool
                        .validate_boundary_restore_page(state, owner, *group_index, page_index)?;
                    Ok(page_index)
                });
            match valid {
                Ok(page_index) => indices.push(page_index),
                Err(error) => {
                    for (_, owner) in owners {
                        let _ = self.pool.retire_request(owner);
                    }
                    return Err(error);
                }
            }
        }
        let mut restores: Vec<BoundaryRestore> = Vec::with_capacity(owners.len());
        for ((group_index, mut owner), page_index) in owners.into_iter().zip(indices) {
            self.pool
                .exchange_boundary_restore_page(state, &mut owner, group_index, page_index)
                .expect("boundary restore page preconditions were validated");
            restores.push(BoundaryRestore {
                group_index,
                page_index,
                owner,
                pending: true,
            });
        }
        self.boundary_restores
            .entry(state.sequence().get())
            .or_default()
            .extend(restores);
        Ok(())
    }

    fn retire_state_auxiliary(&mut self, request_id: u64) -> Result<(), CachePoolError> {
        if let Some(state) = self.state_resources.remove(&request_id) {
            for owner in state
                .restore
                .into_iter()
                .chain(state.snapshots.into_iter().map(|slot| slot.owner))
            {
                self.pool
                    .retire_request(owner)
                    .map_err(|failure| failure.error)?;
            }
        }
        if let Some(restores) = self.boundary_restores.remove(&request_id) {
            for entry in restores {
                self.pool
                    .retire_request(entry.owner)
                    .map_err(|failure| failure.error)?;
            }
        }
        Ok(())
    }

    fn clear_drained_snapshots(&mut self) -> Result<(), CachePoolError> {
        for state in self.state_resources.values_mut() {
            for snapshot in state.snapshots.drain(..) {
                self.pool
                    .retire_request(snapshot.owner)
                    .map_err(|failure| failure.error)?;
            }
            if !state.pending
                && let Some(restore) = state.restore.take()
            {
                self.pool
                    .retire_request(restore)
                    .map_err(|failure| failure.error)?;
            }
        }
        let mut empty_keys = Vec::new();
        for (&request_id, restores) in &mut self.boundary_restores {
            let mut index = 0;
            while index < restores.len() {
                if !restores[index].pending {
                    let entry = restores.swap_remove(index);
                    self.pool
                        .retire_request(entry.owner)
                        .map_err(|failure| failure.error)?;
                } else {
                    index += 1;
                }
            }
            if restores.is_empty() {
                empty_keys.push(request_id);
            }
        }
        for key in empty_keys {
            self.boundary_restores.remove(&key);
        }
        Ok(())
    }

    pub(crate) fn finish_state_initialization(
        &mut self,
        request_ids: impl IntoIterator<Item = u64>,
    ) {
        for id in request_ids {
            if let Some(state) = self.state_resources.get_mut(&id) {
                state.pending = false;
            }
            if let Some(restores) = self.boundary_restores.get_mut(&id) {
                for entry in restores {
                    entry.pending = false;
                }
            }
        }
    }

    pub(crate) fn accept_state_checkpoints(
        &mut self,
        progress: impl IntoIterator<Item = (u64, u32, u32, bool)>,
        checkpoints: &[u64],
    ) -> Result<(), PagedKvError> {
        if checkpoints.is_empty() {
            return Ok(());
        }
        let ids: HashSet<_> = checkpoints.iter().copied().collect();
        if ids.len() != checkpoints.len() {
            return Err(Self::invalid("duplicate state checkpoint receipt"));
        }
        let mut accepted = Vec::with_capacity(ids.len());
        for (request_id, physical, visible, terminal) in progress {
            if let Some(state) = self.state_resources.get(&request_id) {
                for (index, snapshot) in state.snapshots.iter().enumerate() {
                    if !ids.contains(&snapshot.id) {
                        continue;
                    }
                    if snapshot.ready || (!terminal && snapshot.prefix_length > physical) {
                        return Err(Self::invalid(
                            "state checkpoint does not match the accepted cache prefix",
                        ));
                    }
                    accepted.push((
                        request_id,
                        index,
                        !terminal && snapshot.prefix_length <= visible,
                    ));
                }
            }
        }
        if accepted.len() != ids.len() {
            return Err(Self::invalid(
                "unknown state checkpoint reservation or different cohort",
            ));
        }
        // Authenticate the complete report before publishing any ready flag.
        for (request_id, index, ready) in accepted {
            self.state_resources.get_mut(&request_id).unwrap().snapshots[index].ready = ready;
        }
        Ok(())
    }

    pub(crate) fn publish_ready_prefixes(
        &mut self,
        state: &mut RequestPages,
        key: &PrefixKey<'_>,
        resident_tokens: u32,
        prompt_interior: bool,
    ) -> Result<(), CachePoolError> {
        if self.state_demands.is_empty() {
            self.publish(state, key, resident_tokens, false, prompt_interior)?;
        } else {
            while let Some((id, length)) = self
                .state_resources
                .get(&state.sequence().get())
                .and_then(|resources| {
                    resources
                        .snapshots
                        .iter()
                        .find(|slot| slot.ready && slot.prefix_length <= resident_tokens)
                        .map(|slot| (slot.id, slot.prefix_length))
                })
            {
                self.publish_state_prefix(state, id, &key.prefix(length as usize), resident_tokens)?;
            }
        }
        Ok(())
    }

    fn publish_state_prefix(
        &mut self,
        state: &mut RequestPages,
        reservation_id: u64,
        key: &PrefixKey<'_>,
        resident_tokens: u32,
    ) -> Result<(), CachePoolError> {
        let (prefix_length, history_write_end) = self
            .state_resources
            .get(&state.sequence().get())
            .and_then(|state| {
                state
                    .snapshots
                    .iter()
                    .find(|slot| slot.id == reservation_id && slot.ready)
            })
            .map(|slot| (slot.prefix_length, slot.history_write_end))
            .ok_or(CachePoolError::StaleHandle)?;
        if key.len() != prefix_length as usize {
            return Err(CachePoolError::StaleHandle);
        }
        let window_lost = self.layout.groups().iter().any(|group| {
            let Some(window) = group.read_window_tokens() else {
                return false;
            };
            let first_read = prefix_length.saturating_sub(window.get().saturating_sub(1)) / group.block_tokens();
            let last_write = history_write_end.saturating_sub(1) / group.block_tokens();
            last_write.saturating_sub(first_read) >= group.window_resident_blocks().unwrap().get()
        });
        // Sliding-window groups share only the pages a consumer of the checkpoint reads; the rest of the ring is the
        // group's placeholder. The request's part-written block (past the checkpoint) is then never frozen, and the
        // checkpoint pins its read window, not the whole ring. Without a placeholder (a full pool), the whole ring is
        // shared as before, behind the part-written-block guard.
        let masks = if window_lost {
            Vec::new()
        } else {
            self.window_masks(state, prefix_length)
        };
        let window_only = !masks.is_empty() && self.ensure_placeholders(state, &masks);
        let snapshot = self
            .state_resources
            .get_mut(&state.sequence().get())
            .and_then(|state| {
                state
                    .snapshots
                    .iter_mut()
                    .find(|slot| slot.id == reservation_id && slot.ready)
            })
            .ok_or(CachePoolError::StaleHandle)?;
        if window_lost {
            // A wide speculative/continuation lease may overwrite old ring
            // pages. Publish only if the checkpoint's entire read window survives.
            snapshot.ready = false;
            self.state_checkpoints_dropped_window += 1;
            return Ok(());
        }
        if !window_only
            && self.layout.groups().iter().zip(state.groups()).any(|(&group, table)| {
                writes_into_shared_ring(group, table.pages().len(), prefix_length, resident_tokens)
            })
        {
            // The request has already written past the checkpoint into a ring page the checkpoint would share
            // (a verify block or a continuation crossed it before publication). Freezing that page would make the
            // request's next write copy it on write and lose those positions: nothing copies a replaced page
            // (docs/inkling_acceptance.md, "the decode bug"). This checkpoint is not published.
            snapshot.ready = false;
            self.state_checkpoints_dropped_ring += 1;
            return Ok(());
        }
        let history_demands: Vec<_> = self
            .layout
            .groups()
            .iter()
            .enumerate()
            .map(|(index, group)| {
                GroupDemand::new(
                    GroupId::new(index as u32),
                    if group.is_recurrent() {
                        0
                    } else {
                        group.active_blocks(prefix_length).1 as usize
                    },
                )
            })
            .collect();
        let prompt_interior = snapshot.prompt_interior;
        let needs_boundary =
            prompt_interior && resident_tokens == prefix_length && !self.boundary_groups.is_empty();
        let boundary_owners = if needs_boundary {
            match self.allocate_boundary_owners(state.sequence())? {
                Some(owners) => owners,
                None => {
                    if let Some(slot) = self
                        .state_resources
                        .get_mut(&state.sequence().get())
                        .and_then(|s| s.snapshots.iter_mut().find(|slot| slot.id == reservation_id))
                    {
                        slot.ready = false;
                    }
                    return Ok(());
                }
            }
        } else {
            Vec::new()
        };
        let history = match if window_only {
            self.pool.share_request_window(state, &history_demands, &masks)
        } else {
            self.pool.share_request_prefix(state, &history_demands)
        } {
            Ok(history) => history,
            Err(error) => {
                for (_, owner) in boundary_owners {
                    let _ = self.pool.retire_request(owner);
                }
                return Err(error);
            }
        };
        let Some(snapshot) = self
            .state_resources
            .get_mut(&state.sequence().get())
            .and_then(|state| {
                state
                    .snapshots
                    .iter_mut()
                    .find(|slot| slot.id == reservation_id && slot.ready)
            })
        else {
            for (_, owner) in boundary_owners {
                let _ = self.pool.retire_request(owner);
            }
            return Err(CachePoolError::StaleHandle);
        };
        let copied = match self
            .pool
            .share_request_prefix(&mut snapshot.owner, &self.state_demands)
        {
            Ok(copied) => copied,
            Err(error) => {
                for (_, owner) in boundary_owners {
                    let _ = self.pool.retire_request(owner);
                }
                return Err(error);
            }
        };
        let pages = match self
            .pool
            .combine_state_snapshots(history, copied, &self.state_groups)
        {
            Ok(pages) => pages,
            Err(error) => {
                for (_, owner) in boundary_owners {
                    let _ = self.pool.retire_request(owner);
                }
                return Err(error);
            }
        };
        snapshot.ready = false;
        if let Err(error) =
            self.cache_prefix(state.sequence().get(), pages, key, false, prompt_interior)
        {
            for (_, owner) in boundary_owners {
                let _ = self.pool.retire_request(owner);
            }
            return Err(error);
        }
        if !boundary_owners.is_empty() {
            self.attach_boundary_restores(state, prefix_length, boundary_owners)?;
        }
        self.state_checkpoints_published += 1;
        self.state_checkpoints_window_only += u64::from(window_only);
        Ok(())
    }

    /// Per group, which of a checkpoint's shared table indices a consumer reads: for a sliding-window group whose ring
    /// is longer than its read window, the pages of the blocks holding positions `prefix - read .. prefix` (a
    /// consumer resumes writing at `prefix`, block-aligned, and reads at most `read` positions back); `None` for every
    /// other group, and an empty result when no group needs a mask.
    fn window_masks(&self, state: &RequestPages, prefix: u32) -> Vec<Option<Vec<bool>>> {
        let mut any = false;
        let masks = self
            .layout
            .groups()
            .iter()
            .zip(state.groups())
            .map(|(&group, table)| {
                if group.is_recurrent() || !matches!(group.retention(), KvRetention::SlidingWindow { .. }) {
                    return None;
                }
                let read = group.read_window_tokens()?.get();
                let block = group.block_tokens().get();
                debug_assert!(prefix.is_multiple_of(block), "checkpoints are block-aligned");
                let count = group.active_blocks(prefix).1;
                // The snapshot keeps table indices 0..count with the request's ring modulus: a saturated ring must be
                // exactly `count` long for the mask's indices to be the request's (else share the whole ring).
                if table.pages().len() != count as usize
                    && Some(count) == group.window_resident_blocks().map(NonZeroU32::get)
                {
                    debug_assert!(false, "a saturated ring of {} pages, {count} active", table.pages().len());
                    return None;
                }
                // One key of margin: the drafter's window reaches `read` keys before a block's first query
                // (dspark.py: window_left = read), the target's `read - 1`.
                let (lo, hi) = (prefix.saturating_sub(read) / block, prefix.div_ceil(block));
                if hi.saturating_sub(lo) >= count {
                    return None;
                }
                let mut mask = vec![false; count as usize];
                for logical in lo..hi {
                    mask[page_index(group, count as usize, logical)?] = true;
                }
                any = true;
                Some(mask)
            })
            .collect();
        if any { masks } else { Vec::new() }
    }

    /// A placeholder page for every masked group, evicting cached prefixes if the pool is full. False when one cannot
    /// be had (the caller then shares whole rings).
    fn ensure_placeholders(&mut self, state: &RequestPages, masks: &[Option<Vec<bool>>]) -> bool {
        for (index, mask) in masks.iter().enumerate() {
            if mask.as_ref().is_some_and(|mask| mask.contains(&false))
                && self
                    .allocate_with_eviction(|pool| pool.ensure_placeholder(state, GroupId::new(index as u32)))
                    .is_err()
            {
                return false;
            }
        }
        true
    }

    fn demands(&self, context: u32) -> Vec<GroupDemand> {
        self.layout
            .groups()
            .iter()
            .copied()
            .enumerate()
            .map(|(index, group)| {
                let (_, blocks) = group.active_blocks(context);
                GroupDemand::new(GroupId::new(index as u32), blocks as usize)
            })
            .collect()
    }

    pub fn release(&mut self, lease: WriterAccessLease) {
        assert!(self.batch_active, "released a nonexistent KV batch");
        self.pool.release_writer_access(lease);
        self.batch_active = false;
    }

    fn invalid(message: impl Into<String>) -> PagedKvError {
        PagedKvError::Invalid(message.into())
    }

    pub fn acquire(
        &mut self,
        requests: &[RequestResourceRef<'_>],
        steps: &[SequenceStep],
        decode_write_lookahead: u32,
    ) -> Result<PagedKvBatch, PagedKvError> {
        if self.batch_active {
            return Err(Self::invalid(
                "cannot acquire a KV batch before the current batch is released",
            ));
        }
        self.clear_drained_snapshots()?;
        if requests.is_empty() || requests.len() != steps.len() {
            return Err(Self::invalid(
                "KV requests and steps must have equal nonzero lengths",
            ));
        }
        for step in steps {
            let post_length = step
                .token_end()
                .ok_or_else(|| Self::invalid("scheduled token range overflows u32"))?;
            let leased_length = post_length
                .checked_add(if step.phase == crate::Phase::Decode {
                    decode_write_lookahead
                } else {
                    0
                })
                .ok_or_else(|| Self::invalid("decode cache write lookahead overflows u32"))?;
            self.validate_write_span(step.token_start(), leased_length)?;
        }
        for request in requests {
            self.pool.validate_request(request.state)?;
            if request.state.sequence().get() != request.request_id.get() {
                return Err(Self::invalid(format!(
                    "request {} cache pages belong to sequence {}",
                    request.request_id.get(),
                    request.state.sequence().get()
                )));
            }
            if request.state.groups().len() != self.layout.groups().len() {
                return Err(Self::invalid(format!(
                    "request {} has the wrong cache group count",
                    request.request_id.get()
                )));
            }
            for (index, table) in request.state.groups().iter().enumerate() {
                if table.group() != GroupId::new(index as u32) {
                    return Err(Self::invalid(format!(
                        "request {} cache groups are out of order",
                        request.request_id.get()
                    )));
                }
            }
        }
        self.reserve_state_snapshots(requests, steps, decode_write_lookahead)?;

        let append_count = steps
            .iter()
            .map(|step| step.token_count().get() as usize)
            .sum();
        let mut groups = Vec::with_capacity(self.layout.groups().len());
        let mut claims = Vec::<PageAccessClaim>::new();
        let mut shared_reads = HashSet::new();
        for (group_index, group) in self.layout.groups().iter().copied().enumerate() {
            let mut indptr = Vec::with_capacity(requests.len() + 1);
            let mut block_slab_ids = Vec::new();
            let mut block_slotnums = Vec::new();
            let mut first_blocks = Vec::with_capacity(requests.len());
            let mut append_slab_ids = Vec::with_capacity(append_count);
            let mut append_slotnums = Vec::with_capacity(append_count);
            let mut append_offsets = Vec::with_capacity(append_count);
            let mut state_plan = group.is_recurrent().then(|| StatePlan {
                restore_copies: Vec::new(),
                checkpoint_slots: Vec::new(),
            });
            let mut block_copies = Vec::new();
            indptr.push(0);

            for (row, (request, step)) in requests.iter().zip(steps).enumerate() {
                let table = &request.state.groups()[group_index];
                let post_length = step
                    .token_end()
                    .ok_or_else(|| Self::invalid("scheduled token range overflows u32"))?;
                let leased_length = if step.phase == crate::Phase::Decode {
                    post_length
                        .checked_add(decode_write_lookahead)
                        .ok_or_else(|| {
                            Self::invalid("decode cache write lookahead overflows u32")
                        })?
                } else {
                    post_length
                };
                let (first, count) = group.active_blocks(leased_length);
                if count as usize > table.pages().len() {
                    return Err(Self::invalid(format!(
                        "request {} cache group {group_index} needs {count} blocks but reserved {}",
                        request.request_id.get(),
                        table.pages().len()
                    )));
                }
                first_blocks.push(first);
                for logical in first..first + count {
                    let page = page_for(group, table.pages(), logical).ok_or_else(|| {
                        Self::invalid(format!(
                            "request {} cache group {group_index} is missing logical block {logical}",
                            request.request_id.get()
                        ))
                    })?;
                    let (slab_id, slotnum) = self.pool.physical_address(page.handle())?;
                    block_slab_ids.push(slab_id);
                    block_slotnums.push(slotnum);
                    // Every request was authenticated above. A shared prefix
                    // needs one read pin for the batch, even when hundreds of
                    // rows expose that same history in their device tables.
                    // Keep every write claim so conflicting writers still fail
                    // the pool's transactional duplicate check.
                    if page.is_writable() || shared_reads.insert((slab_id, slotnum)) {
                        claims.push(request.state.access_claim(page));
                    }
                }
                indptr.push(
                    u32::try_from(block_slab_ids.len()).map_err(|_| {
                        Self::invalid("cache block table exceeds the u32 CSR range")
                    })?,
                );
                if let Some(state) = &mut state_plan {
                    let resources = &self.state_resources[&request.request_id.get()];
                    if resources.pending {
                        let source = if let Some(owner) = &resources.restore {
                            let page = &owner.groups()[group_index].pages()[0];
                            let source = self.pool.physical_address(page.handle())?;
                            if shared_reads.insert(source) {
                                claims.push(owner.access_claim(page));
                            }
                            source
                        } else {
                            (0, 0)
                        };
                        state.restore_copies.push(StateCopy {
                            row: row as u32,
                            source_slab_id: source.0,
                            source_slotnum: source.1,
                        });
                    }
                    for snapshot in &resources.snapshots {
                        let page = &snapshot.owner.groups()[group_index].pages()[0];
                        let (destination_slab_id, destination_slotnum) =
                            self.pool.physical_address(page.handle())?;
                        claims.push(snapshot.owner.access_claim(page));
                        state.checkpoint_slots.push(StateCheckpointSlot {
                            reservation_id: snapshot.id,
                            row: row as u32,
                            prefix_length: snapshot.prefix_length,
                            destination_slab_id,
                            destination_slotnum,
                        });
                    }
                }
                if let Some(restores) = self.boundary_restores.get(&request.request_id.get()) {
                    for entry in restores
                        .iter()
                        .filter(|entry| entry.pending && entry.group_index == group_index)
                    {
                        let source_page = &entry.owner.groups()[group_index].pages()[0];
                        let source = self.pool.physical_address(source_page.handle())?;
                        if shared_reads.insert(source) {
                            claims.push(entry.owner.access_claim(source_page));
                        }
                        let dest_page = table.pages().get(entry.page_index).ok_or_else(|| {
                            Self::invalid(format!(
                                "request {} cache group {group_index} is missing private boundary block {}",
                                request.request_id.get(),
                                entry.page_index
                            ))
                        })?;
                        let destination = self.pool.physical_address(dest_page.handle())?;
                        block_copies.push(BlockCopy {
                            row: row as u32,
                            source_slab_id: source.0,
                            source_slotnum: source.1,
                            destination_slab_id: destination.0,
                            destination_slotnum: destination.1,
                        });
                    }
                }

                for position in step.token_start()..post_length {
                    let (logical, offset) = if group.is_recurrent() {
                        (0, 0)
                    } else {
                        (
                            position / group.block_tokens(),
                            position % group.block_tokens(),
                        )
                    };
                    let relative = logical.checked_sub(first).filter(|&index| index < count)
                        .ok_or_else(|| Self::invalid(format!(
                            "request {} cache group {group_index} is missing logical block {logical}",
                            request.request_id.get()
                        )))?;
                    let address = indptr[row] as usize + relative as usize;
                    append_slab_ids.push(block_slab_ids[address]);
                    append_slotnums.push(block_slotnums[address]);
                    append_offsets.push(offset);
                }
            }
            let plan = KvGroupPlan {
                group_index: group_index as u32,
                blocks_per_slab: group.blocks_per_slab().get(),
                blocks: Arc::new(KvBlockTable {
                    block_indptr: indptr,
                    block_slab_ids,
                    block_slotnums,
                    block_table_start_indices: first_blocks,
                }),
                append_slab_ids,
                append_slotnums,
                append_block_offsets: append_offsets,
                state: state_plan,
                block_copies,
            };
            plan.validate()?;
            groups.push(plan);
        }

        let lease = self.pool.acquire_writer_access(claims)?;
        self.batch_active = true;
        Ok(PagedKvBatch { groups, lease })
    }

    fn reserve_state_snapshots(
        &mut self,
        requests: &[RequestResourceRef<'_>],
        steps: &[SequenceStep],
        lookahead: u32,
    ) -> Result<(), PagedKvError> {
        let Some(alignment) = self.prefix_alignment() else {
            return Ok(());
        };
        if self.state_demands.is_empty() {
            return Ok(());
        }
        for (request, step) in requests.iter().zip(steps) {
            let end = step
                .token_end()
                .ok_or_else(|| Self::invalid("state checkpoint range overflow"))?;
            let history_write_end = end
                .checked_add(if step.phase == crate::Phase::Decode {
                    lookahead
                } else {
                    0
                })
                .ok_or_else(|| Self::invalid("state checkpoint range overflow"))?;
            let first = if step.phase == crate::Phase::Prefill {
                if self.in_chunk_prefill_checkpoints {
                    let limit = if step.sample {
                        end.saturating_sub(1)
                    } else {
                        end
                    };
                    let interior = (limit / alignment) * alignment;
                    if interior > step.token_start() {
                        u64::from(interior)
                    } else if end.is_multiple_of(alignment) {
                        u64::from(end)
                    } else {
                        continue;
                    }
                } else if end.is_multiple_of(alignment) {
                    u64::from(end)
                } else {
                    continue;
                }
            } else {
                (u64::from(step.token_start()) / u64::from(alignment) + 1) * u64::from(alignment)
            };
            let snapshots = &mut self
                .state_resources
                .get_mut(&request.request_id.get())
                .unwrap()
                .snapshots;
            for prefix_length in (0..2)
                .map(|index| first + index * u64::from(alignment))
                .take_while(|&length| length <= u64::from(history_write_end))
            {
                let Some(id) = self.last_snapshot_id.checked_add(1) else {
                    break;
                };
                let owner = match self
                    .pool
                    .allocate_request(request.state.sequence(), &self.state_demands)
                {
                    Ok(owner) => owner,
                    // Snapshot caching is optional and cannot evict live work.
                    Err(
                        CachePoolError::InsufficientCapacity { .. }
                        | CachePoolError::MetadataAllocation
                        | CachePoolError::WriterIdExhausted,
                    ) => break,
                    Err(error) => return Err(error.into()),
                };
                self.last_snapshot_id = id;
                snapshots.push(StateSnapshotReservation {
                    id,
                    prefix_length: prefix_length as u32,
                    history_write_end,
                    owner,
                    ready: false,
                    prompt_interior: step.phase == crate::Phase::Prefill
                        && (!step.sample || (prefix_length as u32) < end),
                });
            }
        }
        Ok(())
    }
}

pub(crate) struct AdmissionEstimate<'a> {
    layout: &'a KvLayout,
    blocks: Vec<u64>,
    occupied_parents: Vec<HashSet<u32>>,
    shared: HashSet<PageHandle>,
}

impl AdmissionEstimate<'_> {
    pub(crate) fn include(
        &mut self,
        pages: Option<&RequestPages>,
        context: u32,
    ) -> Result<u64, CachePoolError> {
        let mut parents = 0u64;
        for (index, group) in self.layout.groups().iter().copied().enumerate() {
            let count = group.active_blocks(context).1;
            let mut added = u64::from(count);
            if let Some(pages) = pages {
                for page in pages.groups()[index].pages().iter().take(count as usize) {
                    self.occupied_parents[index].insert(page.handle().parent());
                    if group.retention() == KvRetention::FullContext
                        && !group.is_recurrent()
                        && !page.is_writable()
                        && !self.shared.insert(page.handle())
                    {
                        added -= 1;
                    }
                }
            }
            self.blocks[index] = self.blocks[index]
                .checked_add(added)
                .ok_or(CachePoolError::DemandOverflow)?;
            // Live pages cannot relocate to achieve the ideal packing. Their
            // parent identities provide a floor even for fragmented prefixes.
            let group_parents = self.blocks[index]
                .div_ceil(u64::from(group.blocks_per_slab().get()))
                .max(self.occupied_parents[index].len() as u64);
            parents = parents
                .checked_add(group_parents)
                .ok_or(CachePoolError::DemandOverflow)?;
        }
        Ok(parents)
    }
}

impl Drop for PagedKvResources {
    fn drop(&mut self) {
        for mut job in self.jobs.drain(..) {
            if job.0.poll(true).is_none() {
                std::mem::forget(job);
            }
        }
    }
}

fn prefix_alignment(layout: &KvLayout) -> Result<u32, CachePoolError> {
    layout.groups().iter().try_fold(1u32, |alignment, group| {
        lcm(alignment, group.block_tokens().get())
    })
}

fn lcm(left: u32, right: u32) -> Result<u32, CachePoolError> {
    let (mut a, mut b) = (left, right);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    left.checked_mul(right / a)
        .ok_or(CachePoolError::DemandOverflow)
}

/// One request owner selected for a cache batch.
#[derive(Clone, Copy, Debug)]
pub struct RequestResourceRef<'a> {
    pub request_id: RequestId,
    pub state: &'a RequestPages,
}

/// Frozen executor tables and the writer lease keeping their pages valid.
#[derive(Debug)]
#[must_use = "KV batch access must be released or quarantined"]
pub struct PagedKvBatch {
    pub groups: Vec<KvGroupPlan>,
    pub lease: WriterAccessLease,
}

#[derive(Debug, thiserror::Error)]
pub enum PagedKvError {
    #[error(transparent)]
    Cache(#[from] CachePoolError),
    #[error("{0}")]
    Invalid(String),
    /// A storage provider failed after its buffer access finished.
    #[error("{0}")]
    Storage(String),
}

impl From<KvPlanError> for PagedKvError {
    fn from(error: KvPlanError) -> Self {
        Self::Invalid(error.to_string())
    }
}

fn page_for<R>(group: KvGroupLayout, pages: &[R], logical: u32) -> Option<&R> {
    page_index(group, pages.len(), logical).and_then(|index| pages.get(index))
}

/// Whether a sliding-window group's snapshot at `prefix` would share the ring page of a block the request has written
/// only part of (`resident` ends inside it). The snapshot shares page indices `0..count`, `count` the group's active
/// blocks at `prefix`; logical block `b` lives in page `b % page_count`. Only a part-written block is a hazard: the
/// request's next write lands inside it, and copy-on-write would hand it a fresh page without the positions before.
/// Complete blocks past `prefix` stay readable in the shared pages, and the ring reaches them again only at a block
/// start, where a fresh page loses nothing (the review of 36474425); so a chunk end inside the prompt, block-aligned,
/// is still published.
fn writes_into_shared_ring(group: KvGroupLayout, page_count: usize, prefix: u32, resident: u32) -> bool {
    if !matches!(group.retention(), KvRetention::SlidingWindow { .. }) || group.is_recurrent() || resident <= prefix {
        return false;
    }
    let block = group.block_tokens().get();
    if resident.is_multiple_of(block) {
        return false;
    }
    let (_, count) = group.active_blocks(prefix);
    page_index(group, page_count, resident / block).is_some_and(|index| index < count as usize)
}

fn page_index(group: KvGroupLayout, page_count: usize, logical: u32) -> Option<usize> {
    if page_count == 0 {
        return None;
    }
    if group.is_recurrent() {
        return Some(0);
    }
    let logical = logical as usize;
    let index = if matches!(group.retention(), KvRetention::SlidingWindow { .. }) {
        logical % page_count
    } else {
        logical
    };
    (index < page_count).then_some(index)
}

#[cfg(test)]
mod tests {
    use std::num::{NonZeroU32, NonZeroU64};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    use crate::{Phase, TokenRange};

    use super::*;

    fn key(tokens: &[u32]) -> PrefixKey<'_> {
        PrefixKey::new(tokens, &[])
    }

    #[derive(Clone, Debug, Default)]
    struct HeldStorage(Arc<AtomicBool>, Arc<Mutex<Vec<PrefixStorageGroup>>>);
    impl PrefixStorageOperation for HeldStorage {
        fn poll(&mut self, _: bool) -> Option<Result<u32, String>> {
            self.0.load(Ordering::Acquire).then_some(Ok(1))
        }
    }
    impl PrefixStorage for HeldStorage {
        fn lookup(&mut self, _: &PrefixKey<'_>, _: u32) -> StorageOp {
            unreachable!("the test only exports checkpoints")
        }
        fn transfer(
            &mut self,
            _: &PrefixKey<'_>,
            groups: &[PrefixStorageGroup],
            load: bool,
        ) -> StorageOp {
            assert!(!load);
            *self.1.lock().unwrap() = groups.to_vec();
            Box::new(self.clone())
        }
    }

    /// A write-through tier that takes eviction hints when `wants`, and records them.
    #[derive(Clone, Debug, Default)]
    struct HintedStorage(Arc<Mutex<Vec<(bool, [u8; 32])>>>, bool);
    impl PrefixStorageOperation for HintedStorage {
        fn poll(&mut self, _: bool) -> Option<Result<u32, String>> {
            Some(Ok(1))
        }
    }
    impl PrefixStorage for HintedStorage {
        fn lookup(&mut self, _: &PrefixKey<'_>, _: u32) -> StorageOp {
            unreachable!("the test only exports checkpoints")
        }
        fn transfer(&mut self, _: &PrefixKey<'_>, _: &[PrefixStorageGroup], load: bool) -> StorageOp {
            assert!(!load);
            Box::new(self.clone())
        }
        fn wants_eviction_hints(&self) -> bool {
            self.1
        }
        fn evicted(&mut self, namespaced: bool, digest: &[u8; 32]) {
            self.0.lock().unwrap().push((namespaced, *digest));
        }
    }

    #[test]
    fn a_device_eviction_names_the_dropped_prefix_to_a_tier_that_asks() {
        use sha2::{Digest, Sha256};
        let tokens: Vec<u32> = (1..=8).collect();
        let bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        let digest: [u8; 32] = Sha256::digest(&bytes).into();
        for wants in [false, true] {
            let history = KvGroupLayout::new(4, 1, KvRetention::FullContext).unwrap();
            let mut r = PagedKvResources::with_prefix_cache(KvLayout::new(8, vec![history]).unwrap()).unwrap();
            let store = HintedStorage(Arc::default(), wants);
            // as EngineCore::set_prefix_storage attaches a provider
            r.eviction_hints = store.wants_eviction_hints();
            r.storage = Some((
                Box::new(store.clone()),
                NonZeroUsize::new(4).unwrap(),
                PrefixStoragePolicy::WriteThrough,
            ));
            let mut request = r.attach(RequestId::new(NonZeroU64::new(1).unwrap()), 8).unwrap();
            assert!(r.publish_prefix(&mut request, &key(&tokens), 8).unwrap());
            r.poll_storage(false, |_, _, pages| pages).unwrap(); // the write-through store finishes
            r.retire(request).unwrap();
            assert!(store.0.lock().unwrap().is_empty(), "no hint before an eviction");
            assert!(r.evict_one_prefix().unwrap());
            let hints = store.0.lock().unwrap().clone();
            if wants {
                // the digest the tier's own keys are made of: SHA-256 of the prefix's tokens, little-endian u32
                assert_eq!(hints, vec![(false, digest)]);
            } else {
                assert!(hints.is_empty());
            }
            assert!(!r.evict_one_prefix().unwrap());
        }
    }

    #[test]
    fn pending_storage_retains_only_live_window_pages_through_recycling() {
        for (capacity, length, read, first, held) in [
            (96, 4096, Some(128), 31, 33),  // A full snapshot held 64 parents.
            (192, 8576, Some(129), 65, 69), // Live WINDOW slots wrap across 65/0.
            (192, 8576, None, 1, 133),      // Unspecified read window keeps all pages.
        ] {
            let retention = KvRetention::SlidingWindow {
                tokens: NonZeroU32::new(8319).unwrap(),
            };
            let mut window = KvGroupLayout::new(128, 1, retention).unwrap();
            if let Some(read) = read {
                window = window.with_read_window_tokens(read).unwrap();
            }
            let history = KvGroupLayout::new(128, 1, KvRetention::FullContext).unwrap();
            let layout = KvLayout::new(capacity, vec![history, window]).unwrap();
            let mut r = PagedKvResources::with_prefix_cache(layout).unwrap();
            r.set_prefix_cache_policy(256, 128).unwrap();
            let store = HeldStorage::default();
            r.storage = Some((
                Box::new(store.clone()),
                NonZeroUsize::new(1).unwrap(),
                PrefixStoragePolicy::WriteThrough,
            ));
            let id = RequestId::new(NonZeroU64::new(1).unwrap());
            let mut request = r.attach(id, length).unwrap();
            let original = request.groups()[1].pages();
            let expected = (first..length / 128)
                .map(|i| {
                    let index = i as usize % original.len();
                    r.pool.physical_address(original[index].handle()).unwrap()
                })
                .collect::<Vec<_>>();
            assert!(
                r.publish_prefix(&mut request, &key(&vec![7; length as usize]), length)
                    .unwrap()
            );
            {
                let groups = store.1.lock().unwrap();
                assert_eq!(groups[0].1.len(), (length / 128) as usize);
                assert_eq!(groups[1], (first, expected));
            }
            let owner = r.jobs[0].3.as_mut().unwrap();
            let claim = owner.access_claim(&owner.groups()[0].pages()[0]);
            let reader = r.pool.acquire_writer_access(vec![claim]).unwrap();
            // A malformed later mask cannot release the earlier valid group.
            let mut live = Vec::new();
            let mut masks = Vec::new();
            for group in owner.groups() {
                live.extend(group.pages().iter().map(|p| p.handle()));
                masks.push(vec![false; group.pages().len()]);
            }
            masks[1].push(true);
            assert_eq!(
                r.pool.retain_shared_request_pages(owner, &masks),
                Err(CachePoolError::StaleHandle)
            );
            masks[1].pop();
            for mask in &mut masks {
                mask.fill(true);
            }
            r.pool.retain_shared_request_pages(owner, &masks).unwrap();
            r.retire(request).unwrap();
            r.clear_prefix_cache().unwrap();
            assert_eq!(r.metrics().occupied_slabs, held);
            // Allocate every released guard while the source remains in flight.
            let demands = [
                GroupDemand::new(GroupId::new(0), (capacity - held) as usize),
                GroupDemand::new(GroupId::new(1), 0),
            ];
            let sequence = SequenceId::new(2);
            let filler = r.pool.allocate_request(sequence, &demands).unwrap();
            assert_eq!(r.metrics().occupied_slabs, capacity);
            r.poll_storage(false, |_, _, pages| pages).unwrap();
            assert_eq!(r.jobs.len(), 1);
            assert!(
                live.iter()
                    .all(|&handle| r.pool.physical_address(handle).is_ok())
            );
            store.0.store(true, Ordering::Release);
            r.poll_storage(false, |_, _, pages| pages).unwrap();
            assert!(r.pool.physical_address(live[0]).is_ok());
            assert_eq!(r.metrics().occupied_slabs, capacity - held + 1);
            r.pool.release_writer_access(reader);
            assert!(
                live.iter()
                    .all(|&handle| r.pool.physical_address(handle).is_err())
            );
            r.pool.retire_request(filler).unwrap();
            assert_eq!(r.pool.free_parent_count(), capacity as usize);
        }
    }

    #[test]
    fn ancestor_eviction_counts_no_reclaimed_storage_until_the_last_checkpoint() {
        let layout = KvLayout::new(
            2,
            vec![KvGroupLayout::new(2, 2, KvRetention::FullContext).unwrap()],
        )
        .unwrap();
        let mut resources = PagedKvResources::with_prefix_cache(layout).unwrap();
        let id = RequestId::new(NonZeroU64::new(1).unwrap());
        resources.set_prefix_cache_policy(256, 2).unwrap();
        let mut request = resources.attach(id, 0).unwrap();
        resources.ensure_context(&mut request, 0, 2).unwrap();
        resources
            .publish_prefix(&mut request, &key(&[1, 2]), 2)
            .unwrap();
        resources.ensure_context(&mut request, 2, 4).unwrap();
        resources
            .publish_prefix(&mut request, &key(&[1, 2, 3, 4]), 4)
            .unwrap();
        assert_eq!(resources.metrics().groups[0].reclaimable_blocks, 0);
        resources.retire(request).unwrap();

        let cached = resources.metrics();
        assert_eq!(cached.reclaimable_slabs, 1);
        assert_eq!(cached.groups[0].reclaimable_blocks, 2);
        assert!(resources.evict_one_prefix().unwrap());
        let ancestor = resources.metrics();
        assert_eq!(ancestor.groups[0].occupied_blocks, 2);
        assert_eq!(ancestor.prefix.unwrap().reclaimed_blocks, 0);

        assert!(resources.evict_one_prefix().unwrap());
        let empty = resources.metrics();
        assert_eq!(empty.free_slabs, 2);
        assert_eq!(empty.prefix.unwrap().reclaimed_blocks, 2);
        assert_eq!(empty.prefix.unwrap().reclaimed_slabs, 1);
    }

    #[test]
    fn layout_estimate_matches_fresh_pool_allocation() {
        let layout = KvLayout::new(
            20,
            vec![
                KvGroupLayout::new(4, 2, KvRetention::FullContext).unwrap(),
                KvGroupLayout::new(
                    4,
                    4,
                    KvRetention::SlidingWindow {
                        tokens: NonZeroU32::new(5).unwrap(),
                    },
                )
                .unwrap(),
                KvGroupLayout::new_with_family(
                    8,
                    2,
                    KvRetention::FullContext,
                    super::super::kv::KvGroupFamily::State,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let contexts = [0, 1, 4, 5, 17];
        let expected = layout.estimated_parent_count(&contexts).unwrap();
        let mut resources = PagedKvResources::new(layout).unwrap();
        assert_eq!(
            resources.layout.estimated_parent_count(&contexts).unwrap(),
            expected
        );
        let states: Vec<_> = contexts
            .into_iter()
            .enumerate()
            .map(|(index, context)| {
                resources
                    .attach(
                        RequestId::new(NonZeroU64::new(index as u64 + 1).unwrap()),
                        context,
                    )
                    .unwrap()
            })
            .collect();
        assert_eq!(
            u64::from(resources.parent_capacity()) - resources.pool().free_parent_count() as u64,
            expected
        );
        for state in states {
            resources.retire(state).unwrap();
        }
        assert_eq!(resources.pool().free_parent_count(), 20);
    }

    #[test]
    fn admission_preserves_fragmented_shared_prefix_parents() {
        let layout = KvLayout::new(
            8,
            vec![
                KvGroupLayout::new(1, 8, KvRetention::FullContext).unwrap(),
                KvGroupLayout::new(8, 1, KvRetention::FullContext).unwrap(),
            ],
        )
        .unwrap();
        let mut resources = PagedKvResources::new(layout).unwrap();
        let id = |value| RequestId::new(NonZeroU64::new(value).unwrap());
        let demands = |blocks| {
            [
                GroupDemand::new(GroupId::new(0), blocks),
                GroupDemand::new(GroupId::new(1), 0),
            ]
        };
        let mut seed = resources.attach(id(1), 0).unwrap();
        let mut fillers = Vec::new();
        for blocks in 1..=3 {
            resources
                .pool
                .grow_request(&mut seed, &demands(blocks))
                .unwrap();
            // Fill each parent before growing the prefix into another parent.
            let mut filler = resources.attach(id(10 + blocks as u64), 0).unwrap();
            resources
                .pool
                .grow_request(&mut filler, &demands(7))
                .unwrap();
            fillers.push(filler);
        }
        let prefix = resources
            .pool
            .share_request_prefix(&mut seed, &demands(3))
            .unwrap();
        for filler in fillers {
            resources.retire(filler).unwrap();
        }
        resources.retire(seed).unwrap();

        let mut requests = Vec::new();
        for index in 0..2 {
            let mut request = resources.attach(id(20 + index), 0).unwrap();
            resources
                .pool
                .attach_shared_prefix(&mut request, &prefix)
                .unwrap();
            resources.ensure_context(&mut request, 3, 4).unwrap();
            requests.push(request);
        }
        let mut estimate = resources.admission_estimate();
        assert_eq!(estimate.include(Some(&requests[0]), 4).unwrap(), 4);
        assert_eq!(estimate.include(Some(&requests[1]), 4).unwrap(), 5);
        // Three immutable child handles count once, but pin three parents.
        // Each request also owns one private child and a second-group parent.
        assert_eq!(estimate.blocks, [5, 2]);
        assert_eq!(resources.layout.estimated_parent_count(&[4, 4]).unwrap(), 3);
        assert_eq!(8 - resources.pool().free_parent_count(), 5);
        drop(estimate);
        for request in requests {
            resources.retire(request).unwrap();
        }
        resources.pool.retire_cached_prefix(prefix).unwrap();
        assert_eq!(resources.pool().free_parent_count(), 8);
    }

    #[test]
    fn full_and_sliding_groups_share_one_current_batch_lease() {
        let layout = KvLayout::new(
            8,
            vec![
                KvGroupLayout::new(4, 1, KvRetention::FullContext).unwrap(),
                KvGroupLayout::new(
                    2,
                    2,
                    KvRetention::SlidingWindow {
                        tokens: NonZeroU32::new(7).unwrap(),
                    },
                )
                .unwrap()
                .with_read_window_tokens(4)
                .unwrap(),
            ],
        )
        .unwrap();
        let mut resources = PagedKvResources::new(layout).unwrap();
        let id = RequestId::new(NonZeroU64::new(1).unwrap());
        let state = resources.attach(id, 12).unwrap();
        let step = SequenceStep {
            phase: Phase::Prefill,
            tokens: TokenRange {
                start: 0,
                count: NonZeroU32::new(4).unwrap(),
            },
            sample: false,
        };
        let requests = [RequestResourceRef {
            request_id: id,
            state: &state,
        }];
        let access = resources.acquire(&requests, &[step], 0).unwrap();
        assert_eq!(access.groups.len(), 2);
        assert!(resources.acquire(&requests, &[step], 0).is_err());
        resources.release(access.lease);
        resources.retire(state).unwrap();
    }

    #[test]
    fn optional_growth_matches_exclusive_window_reuse_after_snapshot_eviction() {
        let layout = KvLayout::new(
            2,
            vec![
                KvGroupLayout::new(
                    1,
                    1,
                    KvRetention::SlidingWindow {
                        tokens: NonZeroU32::new(2).unwrap(),
                    },
                )
                .unwrap()
                .with_read_window_tokens(1)
                .unwrap(),
            ],
        )
        .unwrap();
        let mut resources = PagedKvResources::with_prefix_cache(layout).unwrap();
        let mut source = resources
            .attach(RequestId::new(NonZeroU64::new(1).unwrap()), 0)
            .unwrap();
        resources.ensure_context(&mut source, 0, 2).unwrap();
        resources
            .publish_prefix(&mut source, &key(&[1, 2]), 2)
            .unwrap();
        let mut peer = resources
            .attach(RequestId::new(NonZeroU64::new(2).unwrap()), 0)
            .unwrap();
        assert_eq!(
            resources
                .restore_prefix(&mut peer, &key(&[1, 2, 3]))
                .unwrap(),
            2
        );
        resources.clear_prefix_cache().unwrap();
        let handles = source.groups()[0]
            .pages()
            .iter()
            .map(|page| page.handle())
            .collect::<Vec<_>>();
        assert!(!resources.can_ensure_contexts(&[(&source, 2, 4)]).unwrap());
        assert!(matches!(
            resources.ensure_context(&mut source, 2, 4),
            Err(CachePoolError::InsufficientCapacity { .. })
        ));
        resources.retire(peer).unwrap();
        assert!(resources.can_ensure_contexts(&[(&source, 2, 4)]).unwrap());
        assert!(
            source.groups()[0]
                .pages()
                .iter()
                .all(|page| !page.is_writable())
        );
        resources.ensure_context(&mut source, 2, 4).unwrap();
        assert_eq!(
            source.groups()[0]
                .pages()
                .iter()
                .map(|page| page.handle())
                .collect::<Vec<_>>(),
            handles
        );
        assert!(
            source.groups()[0]
                .pages()
                .iter()
                .all(|page| page.is_writable())
        );
        resources.retire(source).unwrap();
        assert_eq!(resources.pool().free_parent_count(), 2);
    }

    #[test]
    fn optional_growth_checks_busy_ownership_even_with_free_parents() {
        let layout = KvLayout::new(
            8,
            vec![KvGroupLayout::new(1, 1, KvRetention::FullContext).unwrap()],
        )
        .unwrap();
        let mut resources = PagedKvResources::new(layout).unwrap();
        let mut state = resources
            .attach(RequestId::new(NonZeroU64::new(1).unwrap()), 0)
            .unwrap();
        assert!(!resources.reclaimable(&state));
        resources.ensure_context(&mut state, 0, 1).unwrap();
        assert!(resources.reclaimable(&state));
        let claims = state
            .groups()
            .iter()
            .flat_map(|group| group.pages())
            .map(|page| state.access_claim(page))
            .collect();
        let lease = resources.pool.acquire_writer_access(claims).unwrap();
        assert!(!resources.reclaimable(&state));
        assert!(matches!(
            resources.can_ensure_contexts(&[(&state, 1, 2)]),
            Err(CachePoolError::AccessConflict)
        ));
        assert!(matches!(
            resources.ensure_context(&mut state, 1, 2),
            Err(CachePoolError::AccessConflict)
        ));
        resources.pool.release_writer_access(lease);
        assert!(resources.reclaimable(&state));
        assert!(resources.can_ensure_contexts(&[(&state, 1, 2)]).unwrap());
        resources.ensure_context(&mut state, 1, 2).unwrap();
        resources.retire(state).unwrap();
        assert_eq!(resources.pool().free_parent_count(), 8);
    }

    #[test]
    fn prefix_eviction_recycles_window_pages_when_live_history_fills_the_pool() {
        let layout = KvLayout::new(
            6,
            vec![
                KvGroupLayout::new(1, 1, KvRetention::FullContext).unwrap(),
                KvGroupLayout::new(
                    1,
                    1,
                    KvRetention::SlidingWindow {
                        tokens: NonZeroU32::new(2).unwrap(),
                    },
                )
                .unwrap()
                .with_read_window_tokens(1)
                .unwrap(),
            ],
        )
        .unwrap();
        let mut resources = PagedKvResources::with_prefix_cache(layout).unwrap();
        let mut state = resources
            .attach(RequestId::new(NonZeroU64::new(1).unwrap()), 0)
            .unwrap();
        resources.ensure_context(&mut state, 0, 2).unwrap();
        assert!(
            resources
                .publish_prefix(&mut state, &key(&[1, 2]), 2)
                .unwrap()
        );
        let window = state.groups()[1]
            .pages()
            .iter()
            .map(|page| page.handle())
            .collect::<Vec<_>>();
        resources.ensure_context(&mut state, 2, 4).unwrap();
        assert_eq!(resources.pool().free_parent_count(), 0);
        assert_eq!(
            state.groups()[1]
                .pages()
                .iter()
                .map(|page| page.handle())
                .collect::<Vec<_>>(),
            window
        );
        assert!(
            state.groups()[1]
                .pages()
                .iter()
                .all(|page| page.is_writable())
        );
        resources.retire(state).unwrap();
        resources.clear_prefix_cache().unwrap();
        assert_eq!(resources.pool().free_parent_count(), 6);
    }

    #[test]
    fn request_pages_grow_on_demand_and_reset_for_replay() {
        let layout = KvLayout::new(
            2,
            vec![KvGroupLayout::new(4, 1, KvRetention::FullContext).unwrap()],
        )
        .unwrap();
        let mut resources = PagedKvResources::new(layout).unwrap();
        let id = RequestId::new(NonZeroU64::new(1).unwrap());
        let mut state = resources.attach(id, 0).unwrap();
        assert_eq!(resources.pool().occupied_block_count(), 0);

        resources.ensure_context(&mut state, 0, 5).unwrap();
        assert_eq!(state.groups()[0].pages().len(), 2);
        assert_eq!(resources.pool().occupied_block_count(), 2);
        assert!(matches!(
            resources.ensure_context(&mut state, 5, 9),
            Err(CachePoolError::InsufficientCapacity { .. })
        ));
        assert_eq!(state.groups()[0].pages().len(), 2);

        resources.reset(&mut state).unwrap();
        assert!(state.groups()[0].pages().is_empty());
        assert_eq!(resources.pool().occupied_block_count(), 0);
        resources.ensure_context(&mut state, 0, 4).unwrap();
        assert_eq!(state.groups()[0].pages().len(), 1);
        resources.retire(state).unwrap();
        assert_eq!(resources.pool().occupied_block_count(), 0);
    }

    #[test]
    fn decode_write_lookahead_is_leased_but_not_reported_as_input_append() {
        let layout = KvLayout::new(
            2,
            vec![KvGroupLayout::new(4, 1, KvRetention::FullContext).unwrap()],
        )
        .unwrap();
        let mut resources = PagedKvResources::new(layout).unwrap();
        let id = RequestId::new(NonZeroU64::new(1).unwrap());
        let mut state = resources.attach(id, 0).unwrap();
        resources.ensure_context(&mut state, 4, 8).unwrap();
        let step = SequenceStep {
            phase: Phase::Decode,
            tokens: TokenRange {
                start: 4,
                count: NonZeroU32::new(1).unwrap(),
            },
            sample: true,
        };
        let access = resources
            .acquire(
                &[RequestResourceRef {
                    request_id: id,
                    state: &state,
                }],
                &[step],
                3,
            )
            .unwrap();
        let group = &access.groups[0];
        assert_eq!(group.block_slab_ids.len(), 2);
        assert_eq!(group.block_slotnums.len(), 2);
        assert_eq!(group.append_slab_ids, vec![group.block_slab_ids[1]]);
        assert_eq!(group.append_slotnums, vec![group.block_slotnums[1]]);
        assert_eq!(group.append_block_offsets, vec![0]);
        resources.release(access.lease);
        resources.retire(state).unwrap();
    }

    #[test]
    fn immutable_history_prefix_is_shared_and_suffix_stays_writable() {
        let layout = KvLayout::new(
            4,
            vec![KvGroupLayout::new(2, 1, KvRetention::FullContext).unwrap()],
        )
        .unwrap();
        let mut resources = PagedKvResources::with_prefix_cache(layout).unwrap();
        let first_id = RequestId::new(NonZeroU64::new(1).unwrap());
        let mut first = resources.attach(first_id, 0).unwrap();
        resources.ensure_context(&mut first, 0, 4).unwrap();
        let write = resources
            .acquire(
                &[RequestResourceRef {
                    request_id: first_id,
                    state: &first,
                }],
                &[SequenceStep {
                    phase: Phase::Prefill,
                    tokens: TokenRange {
                        start: 0,
                        count: NonZeroU32::new(4).unwrap(),
                    },
                    sample: false,
                }],
                0,
            )
            .unwrap();
        resources.release(write.lease);
        assert!(
            resources
                .publish_prefix(&mut first, &key(&[10, 11, 12, 13]), 4)
                .unwrap()
        );

        let second_id = RequestId::new(NonZeroU64::new(2).unwrap());
        let mut second = resources.attach(second_id, 0).unwrap();
        assert_eq!(
            resources
                .restore_prefix(&mut second, &key(&[10, 11, 12, 13, 14]))
                .unwrap(),
            4
        );
        assert_eq!(resources.pool().occupied_block_count(), 2);
        resources.ensure_context(&mut second, 4, 5).unwrap();
        assert_eq!(resources.pool().occupied_block_count(), 3);
        let access = resources
            .acquire(
                &[RequestResourceRef {
                    request_id: second_id,
                    state: &second,
                }],
                &[SequenceStep {
                    phase: Phase::Prefill,
                    tokens: TokenRange {
                        start: 4,
                        count: NonZeroU32::new(1).unwrap(),
                    },
                    sample: true,
                }],
                0,
            )
            .unwrap();
        assert_eq!(access.groups[0].block_slab_ids.len(), 3);
        resources.release(access.lease);
        assert_eq!(
            resources.prefix_metrics(),
            Some(PrefixCacheMetrics {
                entries: 1,
                hits: 1,
                ..PrefixCacheMetrics::default()
            })
        );
        resources.retire(second).unwrap();
        resources.retire(first).unwrap();
    }

    #[test]
    fn shared_batch_read_claims_keep_all_tables_and_pin_retired_owners() {
        let layout = KvLayout::new(
            4,
            vec![KvGroupLayout::new(2, 1, KvRetention::FullContext).unwrap()],
        )
        .unwrap();
        let mut resources = PagedKvResources::with_prefix_cache(layout).unwrap();
        let seed_id = RequestId::new(NonZeroU64::new(1).unwrap());
        let mut seed = resources.attach(seed_id, 0).unwrap();
        resources.ensure_context(&mut seed, 0, 4).unwrap();
        resources
            .publish_prefix(&mut seed, &key(&[10, 11, 12, 13]), 4)
            .unwrap();
        resources.retire(seed).unwrap();

        let mut owners = Vec::new();
        for value in 2..=3 {
            let id = RequestId::new(NonZeroU64::new(value).unwrap());
            let mut state = resources.attach(id, 0).unwrap();
            assert_eq!(
                resources
                    .restore_prefix(&mut state, &key(&[10, 11, 12, 13, 20]))
                    .unwrap(),
                4
            );
            resources.ensure_context(&mut state, 4, 5).unwrap();
            owners.push((id, state));
        }
        let steps = [SequenceStep {
            phase: Phase::Decode,
            tokens: TokenRange {
                start: 4,
                count: NonZeroU32::new(1).unwrap(),
            },
            sample: true,
        }; 2];
        let requests = owners
            .iter()
            .map(|(id, state)| RequestResourceRef {
                request_id: *id,
                state,
            })
            .collect::<Vec<_>>();
        let access = resources.acquire(&requests, &steps, 0).unwrap();
        assert_eq!(access.groups[0].block_indptr, [0, 3, 6]);
        let addresses = &access.groups[0].block_slab_ids;
        assert_eq!(&addresses[..2], &addresses[3..5]);
        assert_ne!(addresses[2], addresses[5]);
        assert_eq!(access.lease.len(), 4); // Two shared reads, two distinct writers.
        drop(requests);
        for (_, state) in owners {
            resources.retire(state).unwrap();
        }
        let pinned = resources.metrics();
        assert_eq!(pinned.reclaimable_slabs, 0);
        assert_eq!(pinned.groups[0].cached_blocks, 2);
        assert_eq!(pinned.groups[0].reclaimable_blocks, 0);
        assert_eq!(pinned.groups[0].pinned_blocks, 4);
        resources.clear_prefix_cache().unwrap();
        assert_eq!(resources.pool().occupied_block_count(), 4);
        let evicted = resources.metrics();
        assert_eq!(evicted.groups[0].cached_blocks, 0);
        assert_eq!(evicted.groups[0].pinned_blocks, 4);
        assert_eq!(evicted.prefix.unwrap().reclaimed_blocks, 0);
        assert_eq!(evicted.prefix.unwrap().reclaimed_slabs, 0);
        resources.release(access.lease);
        assert_eq!(resources.pool().free_parent_count(), 4);
        assert_eq!(resources.metrics().groups[0].pinned_blocks, 0);
    }

    #[test]
    fn batch_shared_read_deduplication_never_hides_duplicate_writers() {
        let layout = KvLayout::new(
            1,
            vec![KvGroupLayout::new(2, 1, KvRetention::FullContext).unwrap()],
        )
        .unwrap();
        let mut resources = PagedKvResources::new(layout).unwrap();
        let id = RequestId::new(NonZeroU64::new(1).unwrap());
        let state = resources.attach(id, 2).unwrap();
        let requests = [
            RequestResourceRef {
                request_id: id,
                state: &state,
            },
            RequestResourceRef {
                request_id: id,
                state: &state,
            },
        ];
        let steps = [SequenceStep {
            phase: Phase::Decode,
            tokens: TokenRange {
                start: 0,
                count: NonZeroU32::new(1).unwrap(),
            },
            sample: true,
        }; 2];
        assert!(matches!(
            resources.acquire(&requests, &steps, 0),
            Err(PagedKvError::Cache(CachePoolError::DuplicateAccessClaim))
        ));
        assert!(!resources.batch_active);
        resources.retire(state).unwrap();
        assert_eq!(resources.pool().free_parent_count(), 1);
    }

    #[test]
    fn release_guard_evicts_the_snapshot_holding_a_part_written_page() {
        // Ring of 3 two-token pages (4-token window). Positions 0..=8 written: block 4 (position 8) sits at index 1.
        // A whole-ring snapshot at 8 freezes that page; writing position 9 would copy it on write and lose position 8.
        // Release builds evict the snapshot instead, and the page regains writes in place.
        let layout = KvLayout::new(
            8,
            vec![
                KvGroupLayout::new(2, 1, KvRetention::SlidingWindow { tokens: NonZeroU32::new(4).unwrap() })
                    .unwrap(),
            ],
        )
        .unwrap();
        let mut resources = PagedKvResources::with_prefix_cache(layout).unwrap();
        let id = RequestId::new(NonZeroU64::new(1).unwrap());
        let mut request = resources.attach(id, 0).unwrap();
        for position in 0..9 {
            resources.ensure_context(&mut request, position, position + 1).unwrap();
        }
        assert!(resources.publish_prefix(&mut request, &key(&[1, 2, 3, 4, 5, 6, 7, 8]), 8).unwrap());
        let held = request.groups()[0].pages()[1].handle();
        assert!(!request.groups()[0].pages()[1].is_writable());

        let plan = resources.context_plan(&request, 9, 10).unwrap();
        assert_eq!(plan.live, vec![vec![(1, 4, 1)]]);
        assert_eq!(
            resources.guard_live_copies(&request, &plan.live, true),
            Err(CachePoolError::LiveBlockCopy { group: 0, logical: 4, written: 1 })
        );
        resources.guard_live_copies(&request, &plan.live, false).unwrap();
        let metrics = resources.prefix_metrics().unwrap();
        assert_eq!((metrics.entries, metrics.live_block_evictions, metrics.live_block_copies), (0, 1, 0));
        resources
            .allocate_with_eviction(|pool| pool.replace_shared_pages(&mut request, &plan.replacements))
            .unwrap();
        assert_eq!(request.groups()[0].pages()[1].handle(), held);
        assert!(request.groups()[0].pages()[1].is_writable());
        resources.retire(request).unwrap();
        assert_eq!(resources.pool().occupied_block_count(), 0);
    }

    #[test]
    fn shared_sliding_snapshot_is_copy_on_write_when_ring_advances() {
        let layout = KvLayout::new(
            5,
            vec![
                KvGroupLayout::new(
                    2,
                    1,
                    KvRetention::SlidingWindow {
                        tokens: NonZeroU32::new(4).unwrap(),
                    },
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let mut resources = PagedKvResources::with_prefix_cache(layout).unwrap();
        let first_id = RequestId::new(NonZeroU64::new(1).unwrap());
        let mut first = resources.attach(first_id, 0).unwrap();
        for position in 0..6 {
            resources
                .ensure_context(&mut first, position, position + 1)
                .unwrap();
        }
        let write = resources
            .acquire(
                &[RequestResourceRef {
                    request_id: first_id,
                    state: &first,
                }],
                &[SequenceStep {
                    phase: Phase::Decode,
                    tokens: TokenRange {
                        start: 5,
                        count: NonZeroU32::new(1).unwrap(),
                    },
                    sample: false,
                }],
                0,
            )
            .unwrap();
        resources.release(write.lease);
        resources
            .publish_prefix(&mut first, &key(&[1, 2, 3, 4, 5, 6]), 6)
            .unwrap();

        let second_id = RequestId::new(NonZeroU64::new(2).unwrap());
        let mut second = resources.attach(second_id, 0).unwrap();
        assert_eq!(
            resources
                .restore_prefix(&mut second, &key(&[1, 2, 3, 4, 5, 6, 7]))
                .unwrap(),
            6
        );
        resources.ensure_context(&mut second, 6, 7).unwrap();
        assert_eq!(resources.pool().occupied_block_count(), 4);
        assert!(second.groups()[0].pages()[0].is_writable());
        resources.retire(second).unwrap();
        resources.retire(first).unwrap();
    }

    #[test]
    fn unsafe_window_write_is_rejected_before_copy_on_write() {
        let layout = KvLayout::new(
            20,
            vec![
                KvGroupLayout::new(
                    2,
                    1,
                    KvRetention::SlidingWindow {
                        tokens: NonZeroU32::new(4).unwrap(),
                    },
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let mut resources = PagedKvResources::with_prefix_cache(layout).unwrap();
        let id = RequestId::new(NonZeroU64::new(1).unwrap());
        let mut state = resources.attach(id, 0).unwrap();
        for position in 0..6 {
            resources
                .ensure_context(&mut state, position, position + 1)
                .unwrap();
        }
        resources
            .publish_prefix(&mut state, &key(&(0..6).collect::<Vec<_>>()), 6)
            .unwrap();
        let original = state.groups()[0]
            .pages()
            .iter()
            .map(|page| page.handle())
            .collect::<Vec<_>>();
        assert_eq!(
            resources.ensure_context(&mut state, 6, 12),
            Err(CachePoolError::InvalidWriteSpan {
                requested: 6,
                maximum: 1
            })
        );
        assert_eq!(
            state.groups()[0]
                .pages()
                .iter()
                .map(|page| page.handle())
                .collect::<Vec<_>>(),
            original
        );
        assert_eq!(resources.pool().occupied_block_count(), 3);
        resources.retire(state).unwrap();
    }

    #[test]
    fn chunked_window_prefill_keeps_early_query_history_after_prefix_cow() {
        let group = KvGroupLayout::new(
            2,
            1,
            KvRetention::SlidingWindow {
                tokens: NonZeroU32::new(9).unwrap(),
            },
        )
        .unwrap()
        .with_read_window_tokens(4)
        .unwrap();
        let mut resources =
            PagedKvResources::with_prefix_cache(KvLayout::new(20, vec![group]).unwrap()).unwrap();
        let id = RequestId::new(NonZeroU64::new(1).unwrap());
        let mut state = resources.attach(id, 0).unwrap();
        resources.ensure_context(&mut state, 0, 6).unwrap();
        let history = state.groups()[0]
            .pages()
            .iter()
            .map(|page| resources.pool().physical_address(page.handle()).unwrap())
            .collect::<Vec<_>>();
        resources
            .publish_prefix(&mut state, &key(&(0..6).collect::<Vec<_>>()), 6)
            .unwrap();
        resources.ensure_context(&mut state, 6, 12).unwrap();
        let access = resources
            .acquire(
                &[RequestResourceRef {
                    request_id: id,
                    state: &state,
                }],
                &[SequenceStep {
                    phase: Phase::Prefill,
                    tokens: TokenRange {
                        start: 6,
                        count: NonZeroU32::new(6).unwrap(),
                    },
                    sample: false,
                }],
                0,
            )
            .unwrap();
        let plan = &access.groups[0];
        assert_eq!(plan.block_table_start_indices, vec![1]);
        let addresses = plan
            .block_slab_ids
            .iter()
            .copied()
            .zip(plan.block_slotnums.iter().copied())
            .collect::<Vec<_>>();
        assert_eq!(&addresses[..2], &history[1..]);
        assert_eq!(addresses.len(), 5);
        for (offset, (&slab, &slot)) in plan
            .append_slab_ids
            .iter()
            .zip(&plan.append_slotnums)
            .enumerate()
        {
            assert_eq!((slab, slot), addresses[(6 + offset) / 2 - 1]);
            assert!(!history[1..].contains(&(slab, slot)));
        }
        resources.release(access.lease);
        resources.retire(state).unwrap();
    }

    #[test]
    fn live_allocation_evicts_lru_prefix_pages_under_pressure() {
        let layout = KvLayout::new(
            2,
            vec![KvGroupLayout::new(2, 1, KvRetention::FullContext).unwrap()],
        )
        .unwrap();
        let mut resources = PagedKvResources::with_prefix_cache(layout).unwrap();
        let cached_id = RequestId::new(NonZeroU64::new(1).unwrap());
        let mut cached = resources.attach(cached_id, 0).unwrap();
        resources.ensure_context(&mut cached, 0, 4).unwrap();
        resources
            .publish_prefix(&mut cached, &key(&[1, 2, 3, 4]), 4)
            .unwrap();
        resources.retire(cached).unwrap();
        assert_eq!(resources.pool().occupied_block_count(), 2);

        let live_id = RequestId::new(NonZeroU64::new(2).unwrap());
        let mut live = resources.attach(live_id, 0).unwrap();
        resources.ensure_context(&mut live, 0, 4).unwrap();
        let prefix_metrics = resources.prefix_metrics().unwrap();
        assert_eq!(prefix_metrics.entries, 0);
        assert_eq!(prefix_metrics.evictions, 1);
        assert_eq!(resources.pool().occupied_block_count(), 2);
        resources.retire(live).unwrap();
    }

    #[test]
    fn recurrent_prefix_keeps_input_shared_and_allocates_a_writable_output() {
        let layout = KvLayout::new(
            10,
            vec![
                KvGroupLayout::new(16, 1, KvRetention::FullContext).unwrap(),
                KvGroupLayout::new_with_family(
                    128,
                    6,
                    KvRetention::FullContext,
                    crate::resources::kv::KvGroupFamily::State,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let mut resources = PagedKvResources::with_prefix_cache(layout).unwrap();
        let storage = HeldStorage::default();
        resources.storage = Some((
            Box::new(storage.clone()),
            NonZeroUsize::new(1).unwrap(),
            PrefixStoragePolicy::WriteThroughSelective,
        ));
        let first_id = RequestId::new(NonZeroU64::new(1).unwrap());
        let mut first = resources.attach(first_id, 0).unwrap();
        resources.ensure_context(&mut first, 0, 128).unwrap();
        // Native owns a distinct snapshot destination; acknowledgement never
        // freezes the live mutable state page.
        let access = resources
            .acquire(
                &[RequestResourceRef {
                    request_id: first_id,
                    state: &first,
                }],
                &[SequenceStep {
                    phase: Phase::Prefill,
                    tokens: TokenRange {
                        start: 0,
                        count: NonZeroU32::new(128).unwrap(),
                    },
                    sample: true,
                }],
                0,
            )
            .unwrap();
        let state_plan = access.groups[1].state.as_ref().unwrap();
        assert_eq!(state_plan.restore_copies[0].source_slab_id, 0);
        let live = (
            access.groups[1].block_slab_ids[0],
            access.groups[1].block_slotnums[0],
        );
        let slot = &state_plan.checkpoint_slots[0];
        let snapshot_address = (slot.destination_slab_id, slot.destination_slotnum);
        assert_ne!(live, snapshot_address);
        let receipt = slot.reservation_id;
        let progress = [(first_id.get(), 128, 128, false)];
        assert!(
            resources
                .accept_state_checkpoints(progress, &[receipt + 1])
                .is_err()
        );
        assert!(
            resources
                .accept_state_checkpoints([(first_id.get(), 127, 128, false)], &[receipt])
                .is_err()
        );
        assert!(
            resources
                .accept_state_checkpoints(progress, &[receipt, receipt])
                .is_err()
        );
        assert!(
            resources
                .accept_state_checkpoints([(first_id.get() + 1, 128, 128, false)], &[receipt])
                .is_err()
        );
        assert!(
            resources
                .accept_state_checkpoints(progress, &[receipt, receipt + 1])
                .is_err()
        );
        assert!(
            resources.state_resources[&first_id.get()]
                .snapshots
                .iter()
                .all(|slot| !slot.ready)
        );
        resources
            .accept_state_checkpoints(progress, &[receipt])
            .unwrap();
        resources.finish_state_initialization([first_id.get()]);
        resources.release(access.lease);
        resources
            .publish_state_prefix(&mut first, receipt, &key(&(0..128).collect::<Vec<_>>()), 128)
            .unwrap();
        assert!(resources.jobs.is_empty()); // A cold STATE checkpoint is not exported.
        assert!(first.groups()[1].pages()[0].is_writable());
        assert_eq!(
            resources
                .pool
                .physical_address(first.groups()[1].pages()[0].handle())
                .unwrap(),
            live
        );
        resources.retire(first).unwrap();

        let second_id = RequestId::new(NonZeroU64::new(2).unwrap());
        let mut second = resources.attach(second_id, 0).unwrap();
        assert_eq!(
            resources
                .restore_prefix(&mut second, &key(&(0..129).collect::<Vec<_>>()))
                .unwrap(),
            128
        );
        assert_eq!(storage.1.lock().unwrap()[1].1, vec![snapshot_address]);
        let owner = resources.jobs[0].3.as_ref().unwrap();
        let held = owner.groups()[1].pages()[0].handle();
        resources.ensure_context(&mut second, 128, 129).unwrap();
        let state_pages = second.groups()[1].pages();
        assert_eq!(state_pages.len(), 1);
        assert!(state_pages[0].is_writable());

        let access = resources
            .acquire(
                &[RequestResourceRef {
                    request_id: second_id,
                    state: &second,
                }],
                &[SequenceStep {
                    phase: Phase::Prefill,
                    tokens: TokenRange {
                        start: 128,
                        count: NonZeroU32::new(1).unwrap(),
                    },
                    sample: true,
                }],
                0,
            )
            .unwrap();
        let state = &access.groups[1];
        assert_eq!(state.block_slab_ids.len(), 1);
        assert_eq!(state.block_slotnums.len(), 1);
        assert_eq!(state.append_slab_ids, vec![state.block_slab_ids[0]]);
        assert_eq!(state.append_slotnums, vec![state.block_slotnums[0]]);
        let copy = &state.state.as_ref().unwrap().restore_copies[0];
        assert_eq!((copy.source_slab_id, copy.source_slotnum), snapshot_address);
        assert_ne!(
            (state.block_slab_ids[0], state.block_slotnums[0]),
            snapshot_address
        );
        resources.release(access.lease);
        resources.retire(second).unwrap();
        resources.clear_prefix_cache().unwrap();
        resources.poll_storage(false, |_, _, pages| pages).unwrap();
        assert_eq!(
            resources.pool.physical_address(held).unwrap(),
            snapshot_address
        );
        storage.0.store(true, Ordering::Release);
        resources.poll_storage(false, |_, _, pages| pages).unwrap();
        assert_eq!(resources.pool.free_parent_count(), 10);
    }

    #[test]
    fn private_live_state_is_stable_across_checkpoint_boundaries() {
        let layout = KvLayout::new(
            2,
            vec![
                KvGroupLayout::new_with_family(
                    128,
                    6,
                    KvRetention::FullContext,
                    crate::resources::kv::KvGroupFamily::State,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let mut resources = PagedKvResources::new(layout).unwrap();
        let id = RequestId::new(NonZeroU64::new(1).unwrap());
        let mut state = resources.attach(id, 0).unwrap();

        resources.ensure_context(&mut state, 0, 257).unwrap();

        assert_eq!(state.groups()[0].pages().len(), 1);
        let live = state.groups()[0].pages()[0].handle();
        resources.ensure_context(&mut state, 257, 385).unwrap();
        assert_eq!(state.groups()[0].pages()[0].handle(), live);
        assert!(
            state.groups()[0]
                .pages()
                .iter()
                .all(|page| page.is_writable())
        );
        resources.retire(state).unwrap();
    }

    #[test]
    fn state_initialization_retries_until_a_successful_completion() {
        let layout = KvLayout::new(
            1,
            vec![
                KvGroupLayout::new_with_family(
                    4,
                    1,
                    KvRetention::FullContext,
                    super::super::kv::KvGroupFamily::State,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let mut resources = PagedKvResources::new(layout).unwrap();
        let id = RequestId::new(NonZeroU64::new(1).unwrap());
        let state = resources.attach(id, 1).unwrap();
        for attempt in 0..3 {
            let access = resources
                .acquire(
                    &[RequestResourceRef {
                        request_id: id,
                        state: &state,
                    }],
                    &[SequenceStep {
                        phase: Phase::Prefill,
                        tokens: TokenRange {
                            start: 0,
                            count: NonZeroU32::new(1).unwrap(),
                        },
                        sample: true,
                    }],
                    0,
                )
                .unwrap();
            let copies = &access.groups[0].state.as_ref().unwrap().restore_copies;
            assert_eq!(copies.len(), usize::from(attempt < 2));
            if attempt == 1 {
                resources.finish_state_initialization([id.get()]);
            }
            // Attempt0 models a pre-accept rejection, which must not consume
            // the zero/restore instruction. Attempt1 actually commits it.
            resources.release(access.lease);
        }
        resources.retire(state).unwrap();
        assert_eq!(resources.pool().free_parent_count(), 1);
    }

    #[test]
    fn private_restore_capacity_miss_keeps_the_request_empty() {
        let layout = KvLayout::new(
            2,
            vec![
                KvGroupLayout::new_with_family(
                    2,
                    1,
                    KvRetention::FullContext,
                    super::super::kv::KvGroupFamily::State,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let mut resources = PagedKvResources::with_prefix_cache(layout).unwrap();
        let first_id = RequestId::new(NonZeroU64::new(1).unwrap());
        let mut first = resources.attach(first_id, 2).unwrap();
        let access = resources
            .acquire(
                &[RequestResourceRef {
                    request_id: first_id,
                    state: &first,
                }],
                &[SequenceStep {
                    phase: Phase::Prefill,
                    tokens: TokenRange {
                        start: 0,
                        count: NonZeroU32::new(2).unwrap(),
                    },
                    sample: true,
                }],
                0,
            )
            .unwrap();
        let slot = &access.groups[0].state.as_ref().unwrap().checkpoint_slots[0];
        let receipt = slot.reservation_id;
        resources
            .accept_state_checkpoints([(first_id.get(), 2, 2, false)], &[receipt])
            .unwrap();
        resources.finish_state_initialization([first_id.get()]);
        resources.release(access.lease);
        resources
            .publish_state_prefix(&mut first, receipt, &key(&[1, 2]), 2)
            .unwrap();
        resources.retire(first).unwrap();

        let blocker = resources
            .attach(RequestId::new(NonZeroU64::new(2).unwrap()), 1)
            .unwrap();
        let id = RequestId::new(NonZeroU64::new(3).unwrap());
        let mut request = resources.attach(id, 0).unwrap();
        assert_eq!(
            resources
                .restore_prefix(&mut request, &key(&[1, 2, 3]))
                .unwrap(),
            0
        );
        assert!(request.groups()[0].pages().is_empty());
        assert!(resources.state_resources[&id.get()].restore.is_none());
        assert_eq!(resources.prefix_metrics().unwrap().entries, 1);
        resources.retire(blocker).unwrap();
        resources.ensure_context(&mut request, 0, 1).unwrap();
        assert!(request.groups()[0].pages()[0].is_writable());
        resources.retire(request).unwrap();
        resources.clear_prefix_cache().unwrap();
        assert_eq!(resources.pool().free_parent_count(), 2);
    }

    #[test]
    fn delayed_window_state_checkpoint_requires_its_read_window() {
        for (delayed, overwritten) in [(false, false), (true, false), (true, true)] {
            let layout = KvLayout::new(
                6,
                vec![
                    KvGroupLayout::new(
                        2,
                        1,
                        KvRetention::SlidingWindow {
                            tokens: NonZeroU32::new(5).unwrap(),
                        },
                    )
                    .unwrap()
                    .with_read_window_tokens(2)
                    .unwrap(),
                    KvGroupLayout::new_with_family(
                        4,
                        1,
                        KvRetention::FullContext,
                        super::super::kv::KvGroupFamily::State,
                    )
                    .unwrap(),
                ],
            )
            .unwrap();
            let mut resources = PagedKvResources::with_prefix_cache(layout).unwrap();
            let id = RequestId::new(NonZeroU64::new(1).unwrap());
            let mut request = resources.attach(id, 0).unwrap();
            let (phase, start, count, lookahead) = if delayed {
                // The lease reuses block0, but checkpoint4 only reads block1.
                resources.ensure_context(&mut request, 3, 7).unwrap();
                (Phase::Decode, 3, 1, 3)
            } else {
                resources.ensure_context(&mut request, 0, 4).unwrap();
                (Phase::Prefill, 0, 4, 0)
            };
            let access = resources
                .acquire(
                    &[RequestResourceRef {
                        request_id: id,
                        state: &request,
                    }],
                    &[SequenceStep {
                        phase,
                        tokens: TokenRange {
                            start,
                            count: NonZeroU32::new(count).unwrap(),
                        },
                        sample: true,
                    }],
                    lookahead,
                )
                .unwrap();
            let slot = &access.groups[1].state.as_ref().unwrap().checkpoint_slots[0];
            let receipt = slot.reservation_id;
            // Reset cannot drop pending copies/snapshots while the lease is live.
            assert!(matches!(
                resources.reset(&mut request),
                Err(CachePoolError::AccessConflict)
            ));
            assert_eq!(resources.state_resources[&id.get()].snapshots.len(), 1);
            resources
                .accept_state_checkpoints([(id.get(), 4, 4, false)], &[receipt])
                .unwrap();
            resources.finish_state_initialization([id.get()]);
            resources.release(access.lease);
            if overwritten {
                // An excessively delayed publication must still reject a
                // snapshot once the required block1 has also been overwritten.
                resources
                    .state_resources
                    .get_mut(&id.get())
                    .unwrap()
                    .snapshots[0]
                    .history_write_end = 9;
            }
            resources
                .publish_state_prefix(&mut request, receipt, &key(&[1, 2, 3, 4]), 4)
                .unwrap();
            assert_eq!(
                resources.prefix_metrics().unwrap().entries,
                u64::from(!overwritten)
            );
            assert!(request.groups()[1].pages()[0].is_writable());
            resources.retire(request).unwrap();
            resources.clear_prefix_cache().unwrap();
            assert_eq!(resources.pool().free_parent_count(), 6);
        }
    }

    #[test]
    fn in_chunk_prefill_checkpoint_reserves_publishes_and_restores_interior_boundary() {
        let layout = KvLayout::new(
            12,
            vec![
                KvGroupLayout::new(2, 2, KvRetention::FullContext).unwrap(),
                KvGroupLayout::new_with_family(
                    4,
                    1,
                    KvRetention::FullContext,
                    super::super::kv::KvGroupFamily::State,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        // Default (off): an unaligned prompt end (6 tokens, alignment 4) reserves no snapshot.
        let mut default_resources = PagedKvResources::with_prefix_cache(layout.clone()).unwrap();
        let id0 = RequestId::new(NonZeroU64::new(1).unwrap());
        let req0 = default_resources.attach(id0, 6).unwrap();
        let access0 = default_resources
            .acquire(
                &[RequestResourceRef {
                    request_id: id0,
                    state: &req0,
                }],
                &[SequenceStep {
                    phase: Phase::Prefill,
                    tokens: TokenRange {
                        start: 0,
                        count: NonZeroU32::new(6).unwrap(),
                    },
                    sample: true,
                }],
                0,
            )
            .unwrap();
        assert!(
            access0.groups[1]
                .state
                .as_ref()
                .unwrap()
                .checkpoint_slots
                .is_empty()
        );
        default_resources.release(access0.lease);
        default_resources.retire(req0).unwrap();

        // Enabled: reserves interior boundary 4 inside the single 0..6 prefill step, leaves the
        // tail page (tokens 4..6) writable for decode, retains the prompt boundary across a later
        // decode checkpoint at 8, and restores 4 tokens on a repeat of the same prompt.
        let mut resources = PagedKvResources::with_prefix_cache(layout).unwrap();
        resources.in_chunk_prefill_checkpoints = true;
        let id1 = RequestId::new(NonZeroU64::new(2).unwrap());
        let mut req1 = resources.attach(id1, 6).unwrap();
        let access1 = resources
            .acquire(
                &[RequestResourceRef {
                    request_id: id1,
                    state: &req1,
                }],
                &[SequenceStep {
                    phase: Phase::Prefill,
                    tokens: TokenRange {
                        start: 0,
                        count: NonZeroU32::new(6).unwrap(),
                    },
                    sample: true,
                }],
                0,
            )
            .unwrap();
        let slots1 = &access1.groups[1].state.as_ref().unwrap().checkpoint_slots;
        assert_eq!(slots1.len(), 1);
        assert_eq!(slots1[0].prefix_length, 4);
        let receipt1 = slots1[0].reservation_id;
        resources
            .accept_state_checkpoints([(id1.get(), 6, 6, false)], &[receipt1])
            .unwrap();
        resources.finish_state_initialization([id1.get()]);
        resources.release(access1.lease);
        let prompt = [10u32, 11, 12, 13, 14, 15];
        resources
            .publish_ready_prefixes(&mut req1, &key(&prompt), 6, false)
            .unwrap();
        assert_eq!(resources.prefix_metrics().unwrap().entries, 1);
        // Pages 0..2 (tokens 0..4) are shared; page 2 (tokens 4..6) remains writable for decode.
        assert!(!req1.groups()[0].pages()[0].is_writable());
        assert!(!req1.groups()[0].pages()[1].is_writable());
        assert!(req1.groups()[0].pages()[2].is_writable());
        // F4: advancing req1 through decode to a later aligned boundary (8) retains the
        // prompt boundary at 4 alongside the new decode checkpoint at 8.
        resources.ensure_context(&mut req1, 6, 8).unwrap();
        let access1_dec = resources
            .acquire(
                &[RequestResourceRef {
                    request_id: id1,
                    state: &req1,
                }],
                &[SequenceStep {
                    phase: Phase::Decode,
                    tokens: TokenRange {
                        start: 6,
                        count: NonZeroU32::new(2).unwrap(),
                    },
                    sample: true,
                }],
                0,
            )
            .unwrap();
        let slots1_dec = &access1_dec.groups[1].state.as_ref().unwrap().checkpoint_slots;
        assert_eq!(slots1_dec.len(), 1);
        assert_eq!(slots1_dec[0].prefix_length, 8);
        let receipt1_dec = slots1_dec[0].reservation_id;
        resources
            .accept_state_checkpoints([(id1.get(), 8, 8, false)], &[receipt1_dec])
            .unwrap();
        resources.release(access1_dec.lease);
        let full_seq = [10u32, 11, 12, 13, 14, 15, 16, 17];
        resources
            .publish_ready_prefixes(&mut req1, &key(&full_seq), 8, false)
            .unwrap();
        assert_eq!(resources.prefix_metrics().unwrap().entries, 2);
        resources.retire(req1).unwrap();

        let id2 = RequestId::new(NonZeroU64::new(3).unwrap());
        let mut req2 = resources.attach(id2, 0).unwrap();
        assert_eq!(resources.restore_prefix(&mut req2, &key(&prompt)).unwrap(), 4);
        resources.ensure_context(&mut req2, 4, 6).unwrap();
        // Resumed suffix 4..6 has no aligned boundary > 4: reserves no snapshot.
        let access2 = resources
            .acquire(
                &[RequestResourceRef {
                    request_id: id2,
                    state: &req2,
                }],
                &[SequenceStep {
                    phase: Phase::Prefill,
                    tokens: TokenRange {
                        start: 4,
                        count: NonZeroU32::new(2).unwrap(),
                    },
                    sample: true,
                }],
                0,
            )
            .unwrap();
        assert!(
            access2.groups[1]
                .state
                .as_ref()
                .unwrap()
                .checkpoint_slots
                .is_empty()
        );
        assert_eq!(
            access2.groups[1].state.as_ref().unwrap().restore_copies.len(),
            1
        );
        resources.release(access2.lease);
        resources.retire(req2).unwrap();

        // Both the prompt boundary (4) and decode checkpoint (8) remain restorable.
        let id3 = RequestId::new(NonZeroU64::new(4).unwrap());
        let mut req3 = resources.attach(id3, 0).unwrap();
        let long_prompt = [10u32, 11, 12, 13, 14, 15, 16, 17, 18];
        assert_eq!(
            resources.restore_prefix(&mut req3, &key(&long_prompt)).unwrap(),
            8
        );
        resources.retire(req3).unwrap();

        resources.clear_prefix_cache().unwrap();
        assert_eq!(resources.pool().free_parent_count(), 12);
    }

    #[test]
    fn private_boundary_block_isolates_restored_and_chunk_boundary_pages() {
        let layout = KvLayout::new(
            16,
            vec![
                KvGroupLayout::new(2, 2, KvRetention::FullContext)
                    .unwrap()
                    .with_private_boundary_block(true)
                    .unwrap(),
                KvGroupLayout::new_with_family(
                    4,
                    1,
                    KvRetention::FullContext,
                    super::super::kv::KvGroupFamily::State,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let mut resources = PagedKvResources::with_prefix_cache(layout).unwrap();
        resources.in_chunk_prefill_checkpoints = true;

        // 1. Multi-chunk prefill ending on aligned boundary 4: publishing freezes page 1
        // into the prefix cache and immediately swaps a private writable boundary page
        // into req1 with a pending BlockCopy on group 0 for the continuation chunk.
        let id1 = RequestId::new(NonZeroU64::new(10).unwrap());
        let mut req1 = resources.attach(id1, 0).unwrap();
        resources.ensure_context(&mut req1, 0, 4).unwrap();
        let chunk1 = resources
            .acquire(
                &[RequestResourceRef {
                    request_id: id1,
                    state: &req1,
                }],
                &[SequenceStep {
                    phase: Phase::Prefill,
                    tokens: TokenRange {
                        start: 0,
                        count: NonZeroU32::new(4).unwrap(),
                    },
                    sample: false,
                }],
                0,
            )
            .unwrap();
        assert!(chunk1.groups[0].block_copies.is_empty());
        let receipt = chunk1.groups[1].state.as_ref().unwrap().checkpoint_slots[0].reservation_id;
        resources
            .accept_state_checkpoints([(id1.get(), 4, 4, false)], &[receipt])
            .unwrap();
        resources.finish_state_initialization([id1.get()]);
        resources.release(chunk1.lease);

        let shared_page1_before = req1.groups()[0].pages()[1].handle();
        let prompt = [1u32, 2, 3, 4, 5, 6];
        resources
            .publish_ready_prefixes(&mut req1, &key(&prompt), 4, true)
            .unwrap();
        assert!(!req1.groups()[0].pages()[0].is_writable());
        assert!(req1.groups()[0].pages()[1].is_writable());
        assert_ne!(req1.groups()[0].pages()[1].handle(), shared_page1_before);

        resources.ensure_context(&mut req1, 4, 6).unwrap();
        let chunk2 = resources
            .acquire(
                &[RequestResourceRef {
                    request_id: id1,
                    state: &req1,
                }],
                &[SequenceStep {
                    phase: Phase::Prefill,
                    tokens: TokenRange {
                        start: 4,
                        count: NonZeroU32::new(2).unwrap(),
                    },
                    sample: true,
                }],
                0,
            )
            .unwrap();
        assert_eq!(chunk2.groups[0].block_copies.len(), 1);
        let copy1 = chunk2.groups[0].block_copies[0];
        assert_eq!(copy1.row, 0);
        assert_ne!(
            (copy1.source_slab_id, copy1.source_slotnum),
            (copy1.destination_slab_id, copy1.destination_slotnum)
        );
        resources.finish_state_initialization([id1.get()]);
        resources.release(chunk2.lease);
        resources.retire(req1).unwrap();

        // 2. Prefix-cache restore for req2 at boundary 4 also gives req2 a private writable
        // boundary page (page 1) and emits a one-shot BlockCopy on its first prefill step.
        let id2 = RequestId::new(NonZeroU64::new(11).unwrap());
        let mut req2 = resources.attach(id2, 0).unwrap();
        let prompt2 = [1u32, 2, 3, 4, 99, 100];
        assert_eq!(resources.restore_prefix(&mut req2, &key(&prompt2)).unwrap(), 4);
        assert!(!req2.groups()[0].pages()[0].is_writable());
        assert!(req2.groups()[0].pages()[1].is_writable());
        assert_ne!(req2.groups()[0].pages()[1].handle(), shared_page1_before);

        resources.ensure_context(&mut req2, 4, 6).unwrap();
        let resume = resources
            .acquire(
                &[RequestResourceRef {
                    request_id: id2,
                    state: &req2,
                }],
                &[SequenceStep {
                    phase: Phase::Prefill,
                    tokens: TokenRange {
                        start: 4,
                        count: NonZeroU32::new(2).unwrap(),
                    },
                    sample: true,
                }],
                0,
            )
            .unwrap();
        assert_eq!(resume.groups[0].block_copies.len(), 1);
        assert_eq!(
            resume.groups[0].block_copies[0].source_slab_id,
            copy1.source_slab_id
        );
        assert_eq!(
            resume.groups[0].block_copies[0].source_slotnum,
            copy1.source_slotnum
        );
        resources.finish_state_initialization([id2.get()]);
        resources.release(resume.lease);

        // Next step (decode) has drained the one-shot boundary restore and emits no BlockCopy.
        resources.ensure_context(&mut req2, 6, 7).unwrap();
        let dec = resources
            .acquire(
                &[RequestResourceRef {
                    request_id: id2,
                    state: &req2,
                }],
                &[SequenceStep {
                    phase: Phase::Decode,
                    tokens: TokenRange {
                        start: 6,
                        count: NonZeroU32::new(1).unwrap(),
                    },
                    sample: true,
                }],
                0,
            )
            .unwrap();
        assert!(dec.groups[0].block_copies.is_empty());
        resources.release(dec.lease);
        resources.retire(req2).unwrap();

        resources.clear_prefix_cache().unwrap();
        assert_eq!(resources.pool().free_parent_count(), 16);
    }
}
