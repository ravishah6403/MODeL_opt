# MODeL
Code for MODeL optimiser used in DA 422 presentation.

## Quickstart
### Setup
Installing MODeL in your Python environment is simple:

```bash
git clone https://github.com/ravishah6403/MODeL_opt
cd MODEL_opt
conda create --name model_opt python=3.10
conda activate model_opt
pip install . gurobipy==9.5.2
```

**Notes**:

- Regarding PyTorch dependencies:
  - The above `pip install` command will attempt to install `torch`, `torchaudio`, `torchvision`, and `torchtext` based on default distributions. To install for your CUDA version/OS, see the [PyTorch Getting Started](https://pytorch.org/get-started/locally/) documentation, appending the `--extra-index-url` flag and value to the above install command as needed: `pip install . gurobipy==9.5.2 --extra-index-url <url>`
- Regarding Gurobi dependency:
  - MODeL is tested with Gurobi 9.5.2; use your own license or version as needed: `pip install . gurobipy==<your Gurobi version here>`. 
  - Different Girobi versions are slightly different numerically. Hence using a Gurobu version different from what we are using in this repo could lead to different solutions in our benchmarks and test cases, although those different solutions should have the same objective value.
  - You can view the steps below to setup Gurobi's license:

<details>
<summary><b>Steps to Setup Gurobi License</b></summary>

1. Make an academic account with Gurobi at: https://pages.gurobi.com/registration
2. Request an acadmic license at: https://www.gurobi.com/downloads/end-user-license-agreement-academic/
3. Install the license by running the `grbgetkey` command at the end of the page. If you save the license to a non-default location (outside your home directory), you will need to export the `GRB_LICENSE_FILE` variable with the path to the licence.
4. In your `~/.bashrc` you can setup the following environment variables:
```
# Gurobi
export OLLA_GUROBI_ISV_NAME=...
export OLLA_GUROBI_ISV_APP_NAME=...
export OLLA_GUROBI_ISV_EXPIRATION=...
export OLLA_GUROBI_ISV_CODE=...
```

</details>

### Benchmark
To run the benchmark and reproduce result in presentation:
```bash
python gpu_memory_compare.py
```

## Citation
Steiner, B., Elhoushi, M., Kahn, J., & Hegarty, J. (2023). MODeL: Memory Optimizations for Deep Learning (ICML 2023). GitHub. https://github.com/facebookresearch/model_opt