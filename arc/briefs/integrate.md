# Lane brief: integration conflict

Confirmed levers conflict when merged into the integration branch: $CONFLICTS. Your worktree is on the integration
branch's head. Merge the listed lane branches by hand (`git merge` is not available to lanes; read their changes with
`$LT git ... show <commit>` and apply them with Edit, keeping both levers' intent), commit through the lane tool, and gate
the combination.
