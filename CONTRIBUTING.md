<!--
SPDX-FileCopyrightText: 2026 Khant

SPDX-License-Identifier: MIT
-->

# Contributing

Thanks for helping. A few ground rules keep the project legally clean:

1. **Your own work only.** Only submit code, text or images you wrote or have the right to share under the MIT licence.
   Do not paste code from projects with an incompatible licence (for example GPL) and do not add copied snippets
   without their licence and credit.
2. **Inbound = outbound.** By submitting a contribution you agree that it is licensed under the same MIT licence as
   the project. Please add `Signed-off-by` to your commits (`git commit -s`), which states that you have the right to
   submit it (Developer Certificate of Origin, https://developercertificate.org).
3. **No private data in the repo.** Do not add photos of identifiable people, client work, models, trained weights, or
   watermark maps learned from someone else's photos. Examples must use made-up images (see `examples/make_example.py`).
4. **New files need licence headers.** Copy the short header from any existing `.py` file, or let the REUSE tool add it
   (`reuse annotate --copyright "Your Name" --license MIT <file>`), and check the result with `reuse lint`.
5. **Tests.** Run `python tests/test_synthetic.py`, `python tests/test_single.py` and `python tests/test_multisize.py`;
   each should print `OK`.
