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

`spopt.locate` uses `PuLP` to build its models and defaults to CBC solver(`pulp.PULP_CBC_CMD()`)

`pip install spopt` installs `PuLP` with its bundled `CBC` executable (`pulp.PULP_CBC_CMD()`), whereas `pulp.COIN_CMD()` expects a standalone system-wide `cbc` installation. 
 On Apple Silicon Macs this throws an `OSError: [Errno 86] Bad CPU type in executable` 

* **Install `cbc` via your system package manager**
  * **macOS (Homebrew):** `brew install cbc`
  Then pass model.solve(pulp.COIN_CMD()) 


