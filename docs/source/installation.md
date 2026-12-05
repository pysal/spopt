# Installation

spopt supports Python >= [3.12](https://docs.python.org/3.12/). Please make sure that
you are operating in a Python 3 environment.

## Installing released version

spopt is available on the [Python Package Index](https://pypi.org/project/spopt/).
Therefore, you can either install directly with `pip` from the command line:

```sh
pip install -U spopt
```

or download the source distribution (.tar.gz) and decompress it to your selected
destination. Open a command shell and navigate to the decompressed folder. Type:

```sh
pip install .
```

You may also install the latest stable spopt via conda-forge channel by running:

```sh
conda install --channel conda-forge spopt
```

## Installing development version

Potentially, you might want to use the newest features in the development version of
spopt on github - [`pysal/spopt`](https://github.com/pysal/spopt) while have not been
incorporated in the Pypi released version. You can achieve that by installing
[`pysal/spopt`](https://github.com/pysal/spopt)

```sh
pip install git+https://github.com/pysal/spopt.git
```

You can also [fork](https://help.github.com/articles/fork-a-repo/ ) the
[`pysal/spopt`](https://github.com/pysal/spopt) repo and create a local clone of your
fork. By making changes to your local clone and submitting a pull request to
[`pysal/spopt`](https://github.com/pysal/spopt), you can contribute to spopt
development.

## Optimization solvers (`PuLP` / `CBC`)

Models in `spopt.locate` formulate mixed-integer linear programs via [`PuLP`](https://coin-or.github.io/pulp/) and default to the open-source [`COIN-OR CBC`](https://github.com/coin-or/Cbc) solver (`pulp.PULP_CBC_CMD()`).

### Recommended setup (`conda-forge`)

Installing `spopt` via `conda` or `mamba` from `conda-forge` is strongly recommended over `pip`, as it installs native solver binaries cleanly across Linux, Windows, and macOS (Intel and Apple Silicon):

```sh
conda install --channel conda-forge spopt coincbc
```

You can verify that `PuLP` can execute `CBC` properly in your environment by running:

```sh
pulptest
```

### Installing via `pip` and troubleshooting `CBC`

`pip install spopt` installs `PuLP` with its bundled `CBC` executable (`pulp.PULP_CBC_CMD()`), whereas `pulp.COIN_CMD()` expects a standalone system-wide `cbc` installation. If you encounter solver execution errors (`PulpSolverError: Pulp: cannot execute cbc` or `OSError: [Errno 86] Bad CPU type in executable` on Apple Silicon):

* **Install `cbc` via your system package manager** and pass its path explicitly:
  * **macOS (Homebrew):** `brew install cbc`
  * **Ubuntu / Debian:** `sudo apt-get install coinor-cbc`

  ```python
  import shutil
  import pulp

  solver = pulp.PULP_CBC_CMD(path=shutil.which("cbc"), msg=False)
  model.solve(solver)
  ```
* **Windows `cannot execute cbc.exe` workaround:** Passing `keepFiles=True` (`pulp.PULP_CBC_CMD(keepFiles=True)`) can resolve temporary file permission/execution issues on some Windows setups.

For additional solver backends (`GLPK`, `HiGHS`, `GUROBI`, `CPLEX`, etc.), see the [`PuLP` solver configuration documentation](https://coin-or.github.io/pulp/guides/how_to_configure_solvers.html).