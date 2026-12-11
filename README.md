# Milvus Python SDK

[![version](https://img.shields.io/pypi/v/pymilvus.svg?color=blue)](https://pypi.org/project/pymilvus/)
[![Supported Python Versions](https://img.shields.io/pypi/pyversions/pymilvus?logo=python&logoColor=blue)](https://pypi.org/project/pymilvus/)
[![Downloads](https://static.pepy.tech/badge/pymilvus)](https://pepy.tech/project/pymilvus)
[![Downloads](https://static.pepy.tech/badge/pymilvus/month)](https://pepy.tech/project/pymilvus)
[![Downloads](https://static.pepy.tech/badge/pymilvus/week)](https://pepy.tech/project/pymilvus)

[![license](https://img.shields.io/hexpm/l/plug.svg?color=green)](https://github.com/milvus-io/pymilvus/blob/master/LICENSE)
![Static Badge](https://img.shields.io/badge/slack-%23py--milvus-blue?style=social&logo=slack&link=https%3A%2F%2Fmilvusio.slack.com%2Farchives%2FC024XTWMT4L)

Python SDK for [Milvus](https://github.com/milvus-io/milvus). To contribute code to this project, please read our [contribution guidelines](https://github.com/milvus-io/milvus/blob/master/CONTRIBUTING.md) first. If you have some ideas or encounter a problem, you can find us in the Slack channel [#py-milvus](https://milvusio.slack.com/archives/C024XTWMT4L).


## Compatibility
The following collection shows Milvus versions and recommended PyMilvus versions:

|Milvus version| Recommended PyMilvus version |
|:-----:|:-----:|
| 1.0.\* | 1.0.1 |
| 1.1.\* | 1.1.2 |
| 2.0.\* | 2.0.2 |
| 2.1.\* | 2.1.3 |
| 2.2.\* | 2.2.15 |
| 2.3.\* | 2.3.7 |
| 2.4.\* | 2.4.X |
| 2.5.\* | 2.5.X |
| 2.6.\* | 2.6.X |
| 3.0.\* | 3.0.X |


## Installation

You can install PyMilvus via `pip` or `pip3` for Python 3.9+:

```shell
$ pip3 install pymilvus
$ pip3 install pymilvus[model] # for milvus-model
$ pip3 install pymilvus[bulk_writer] # for bulk_writer
```

You can install a specific version of PyMilvus by:

```shell
$ pip3 install pymilvus==2.4.10
```

You can upgrade PyMilvus to the latest version by:

```shell
$ pip3 install --upgrade pymilvus
```

## FAQ
Local development commands use [uv](https://docs.astral.sh/uv/). Install uv before running the
`make` targets below.

Q1. How to get submodules?

A1. The following command will get the protos matching to the generated files, for protos of certain version, see
[milvus-proto](https://github.com/milvus-io/milvus-proto#usage) for details.
```shell
$ git submodule update --init
```

Q2. How to generate python files from milvus-proto?

A2.
```shell
$ make gen_proto
```

Q3. How to use the local PyMilvus repository for Milvus server?

A3.
```shell
$ make install
```

Q4. How to check and auto-fix the coding styles?

A4.
```shell
make lint
make format
```

Q5. How to set up pre-commit hooks to automatically check and fix the coding styles?

Once installed, the hooks will automatically run `make format` and `make lint` before each commit. If the checks fail, the commit will be aborted, and you'll need to fix the issues before committing again.

A5. Pre-commit hooks help ensure code quality by automatically running linting and formatting checks before each commit.
```shell
# Install pre-commit (if not already installed)
$ uv tool install pre-commit

# Install the git hook scripts
$ pre-commit install
```

Q7. How to run the maintained test suites?

A7
```shell
$ uv sync --group dev
$ make unittest
$ make integration-lite
```

Q8. `zsh: no matches found: pymilvus[model]`, how do I solve this?

A8
```shell
$ pip install "pymilvus[model]"
```

### gRPC compression

Set `grpc_compression="gzip"` on either client to compress outgoing gRPC
messages using stock grpcio. Omitting the option uses grpcio's default.
The server chooses its response encoding. The official Milvus 3.0.6 standalone
image rejects DEFLATE. Both clients raise `ConnectionConfigException` before
connecting if you pass `grpc_compression="deflate"`.

```python
from pymilvus import AsyncMilvusClient, MilvusClient

client = MilvusClient(uri="http://localhost:19530", grpc_compression="gzip")
async_client = AsyncMilvusClient(uri="http://localhost:19530", grpc_compression="gzip")
```

## Documentation

Documentation is available online: https://milvus.io/api-reference/pymilvus/v2.6.x/About.md

## Developing package releases

The [development publish workflow](https://github.com/milvus-io/pymilvus/blob/master/.github/workflows/publish_dev_package.yml) builds packages from `master` and uploads them to [Test PyPI](https://test.pypi.org/project/pymilvus/#history).

Development versions use the `X.Y.ZrcN` format. `N` is the commit distance from the Git tag used to calculate the version.

Pick a version from the Test PyPI release history. Download its wheel from Test PyPI without dependencies, then install the wheel so pip resolves its dependencies from the regular package index:

```shell
python -m pip download --no-deps --only-binary=:all: --index-url https://test.pypi.org/simple/ pymilvus==3.1.0rc117
python -m pip install ./pymilvus-3.1.0rc117-py3-none-any.whl
```

## License
[Apache License 2.0](LICENSE)
