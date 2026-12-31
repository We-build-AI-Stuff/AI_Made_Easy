# Next release plan from 3.11.0

The [3.11 roadmap](ROADMAP_3.11.md) describes the current baseline. The 3.12
proposals in PRs #88–92 closed without merging. Review them individually before
choosing the next version. No open issues were listed on 2026-12-28.

1. **Protect experiment history first.** Read epoch logs incrementally. Keep
   valid events before and after broken lines. Test interrupted exports against
   existing files. Keep CSV and Parquet column order and project filtering.
2. **Make runs portable.** Review the pending JSONL branch against these changes.
   Check one object per line, Unicode, empty histories, non-finite metrics and
   project filters across CLI, API and web. Measure peak memory on a large log.
   Epoch CSV uses a temporary buffer for column discovery. Parquet exports use
   one schema and up to 4,096 rows per group. For wide tables the writer targets
   131,072 cells per group, with at least one row. A metric added in the last
   epoch counts toward the width of every group. Larger exports use a temporary
   file next to the destination. This reduces peak memory at the cost of extra
   disk space and conversion time. The writer reads complete columns directly
   and fills gaps only in sparse columns. Compare both cases against a single
   table when checking timing, memory and output accuracy on real histories.
3. **Recover verified 3.12 fixes.** Recheck desktop shutdown and resume races
   from #88 first. Run GPU sharding on real hardware before claiming support
   has been validated there. Then test GGUF output against reference predictions
   (#89) and group thresholds on reordered rows (#90).
4. **Check compatibility before shipping.** CI and Docker use PyTorch below 2.16
   while graph training and ONNX/OpenVINO export depend on TorchScript. Use
   `pip install -c constraints.txt -e ".[dev,torch,vision,vision-tasks,graph,export,openvino]"` to reproduce locally.
   Evaluate #91 separately. Compare
   ONNX outputs on every sample, including repeated Mask2Former runs. Keep the
   existing exporter until parity is demonstrated. Run desktop, web and CLI
   checks on the candidate commit. Update release notes and obtain approval
   before tagging or publishing.
