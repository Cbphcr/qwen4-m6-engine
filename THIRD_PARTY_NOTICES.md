# Third-Party Notices

Original source code, Metal 4.0 shaders, runtime orchestration, and documentation in this repository are licensed under the **MIT + NO CLAUDE License (`LicenseRef-MITNC-1.0`)** (see [LICENSE](./LICENSE)).

The quantization codebook lookup tables listed below are derived from **ggml** and remain licensed under their original **MIT License**:

- `shaders/quant_tables.metal` (`iq3s_grid`, `iq2s_grid`)
- `shaders/soa_kernels.metal` (`iq3xxs_grid`, `ksigns_iq2xs`)
- `src/repacker.cpp` and `src/ple_prefetch.cpp` (`kvalues_iq4nl`)

---

## ggml (MIT License)

```text
MIT License

Copyright (c) 2023-2024 The ggml authors

Permission is hereby granted, free of charge, to any person or entity
obtaining a copy of this software and associated documentation files (the
"Software"), to deal in the Software without restriction, including without
limitation the rights to use, copy, modify, merge, publish, distribute,
sublicense, and/or sell copies of the Software, and to permit persons to
whom the Software is furnished to do so, subject to the following
conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.
```
