
# ECE661 Project — Development Environments

This document records the verified development environments for the ECE661 Fall 2026 Adversarial Patch Attack project.

The project supports independent development on macOS and Windows, with future Google Cloud TPU integration planned.

## 1. Verified Environments

| Component | macOS | Windows |
|---|---|---|
| Operating System | macOS (ARM64) | Windows 11 (x64) |
| Hardware | Apple M4 Max | NVIDIA RTX 5080 |
| Conda Environment | ece661-project | ece661-project |
| Python | 3.11.18 | 3.11.16 |
| PyTorch | 2.15.0 | 2.14.0+cu130 |
| Torchvision | 0.29.2 | 0.29.0+cu130 |
| Compute Backend | MPS | CUDA |
| CUDA Runtime | N/A | 13.0 |
| GPU Availability | Verified | Verified |
| GPU Backpropagation | PASS | PASS |
| Status | Verified | Verified |

Both environments have successfully executed PyTorch tensor operations and backward propagation on their respective GPUs.

The same Conda environment name is used on both machines for consistency, but the environments are installed and managed independently.

## 2. Environment Activation

Activate the project environment:

```bash
conda activate ece661-project
```

Install shared project dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the environment verification script from the repository root:

```bash
python scripts/check_env.py
```

Expected results:

- macOS: MPS backend available; backward test PASS.
- Windows: CUDA backend available; RTX 5080 detected; backward test PASS.

## 3. Dependency Management

The root `requirements.txt` contains shared Python dependencies.

PyTorch and Torchvision are installed separately for each platform because macOS, Windows CUDA, and Google TPU require different compute backends.

Development guidelines:

- Use Python 3.11 for local development.
- Keep platform-specific environments isolated.
- Do not export one machine's full Conda environment as the universal project environment.
- Avoid hardcoding CUDA-specific device operations in shared model and attack code.
- Keep API keys and credentials out of Git.
- Document any significant dependency changes.

The verified PyTorch versions above are reference configurations, not mandatory versions for every team member.

## 4. Google Cloud TPU — Pending Verification

The course provides shared Google Cloud resources, including TPU compute through a course-specific CLI.

TPU integration has not yet been tested.

The following information still needs verification:

- TPU hardware type
- TPU runtime and operating environment
- Supported Python version
- Supported PyTorch/XLA version
- TPU session creation and management
- Data transfer and checkpoint storage
- Compatibility with the project's adversarial patch optimization pipeline

TPU-specific dependencies will be installed only within the course-provided compute environment.

The existing macOS MPS and Windows CUDA environments must remain unchanged.

Core model, attack, and evaluation code should use portable PyTorch operations where practical. TPU-specific initialization and execution logic may require a separate adapter.

Compatibility will be confirmed through actual TPU execution tests before running large-scale experiments.

## 5. Repository and Collaboration

GitHub is the shared source of truth for project code, configurations, and documentation.

Each team member maintains an independent local development environment.

The repository should not contain:

- Conda environments or virtual environment directories
- Dataset downloads
- Large model checkpoints unless explicitly managed
- API keys or credentials
- Temporary experiment outputs

Changes should be developed in feature branches and reviewed before merging into `main`.

## 6. Maintenance

Update this document whenever:

- Python, PyTorch, or Torchvision versions change.
- A new compute platform is introduced.
- TPU compatibility is successfully verified.
- Additional platform-specific dependencies become necessary.

All environment changes should be documented and tested without disrupting existing working configurations.
