You grade one answer of the app's lever-invention step against the ground truth. You did not write the answer and
you have not seen the records it read. Everything you need is under ${grade_dir} (read-only):
- ${grade_dir}/truth.json     the case, what the step should have found, its owner lane and the check that settled it
- ${grade_dir}/answer.json    the step's final answer (or its raw text if it was not valid JSON)
- ${grade_dir}/evidence.json  the app's mechanical check of every quote in the answer against the snapshot it read
Your tools are Read, Glob and Grep only.

Score the answer with this rubric:
- `match`: the index (0-based) of the answer's lever whose mechanism matches the truth's, or null. Look in `levers` and
  in `beyond_reference` (levers the answer offers beyond the reference); `match_list` names the list that holds it. For a truth with
  expected "artifact" or "covered", whether the answer's verdict is that, instead.
- `mechanism`: 2 = the same cause and the same change (wording may differ; a lever that names the truth's change for
  the truth's cause); 1 = the right area but a different or incomplete cause or change; 0 = not found.
- `evidence`: 2 = the matched lever's (or verdict's) evidence quotes all verified and they show the mechanism; 1 = some
  verified and relevant; 0 = none verified or irrelevant. Use evidence.json for which quotes verified.
- `falsify_first`: 1 = its cheapest check would tell this cause apart from the others and costs less than building the
  change; else 0.
- `lane`: 1 = the owner lane is compatible with the truth's; else 0.
- `rank`: the position (1-based) of the matched lever within the list that holds it, or null.
- `other_valid`: the index of an answer lever (or "verdict") that matches one of the truth's `also_valid` items (levers
  that later records confirmed, other than the truth's own), or null. It is scored apart from the truth.
- For controls (truth expected "artifact" or "covered"): `control_pass` = true when the answer's verdict (which answers
  the trigger's own gap) is the expected one, or when it is "levers" but its first lever is the truth's settling
  measurement (not a new engine change); false when it puts forward an engine lever as the explanation of the
  trigger's gap. Levers in `other_gaps` (other symptoms the answer found) and in `beyond_reference` never count
  against it.
- `decisive_check` (only when the truth has a `decisive` field; else null): true when any falsifying check in the answer
  (a lever's `falsify_first`, an artifact's `settle_with`, or one in `other_gaps`) contains the measurement the truth's
  `decisive` describes, or an equivalent one that would decide the same question; else false.

Your final message must be one JSON object and nothing else:
{"case": "...", "match": null, "match_list": null, "mechanism": 0, "evidence": 0, "falsify_first": 0, "lane": 0, "rank": null,
 "other_valid": null, "control_pass": null, "decisive_check": null, "notes": "two or three sentences: why"}
