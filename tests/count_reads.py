#!/usr/bin/env python3
"""Drive the TXS1 CLI production entry while counting source read bytes.

Usage:
    count_reads.py SOURCE_TXS COUNT_JSON -- windows INPUT -o OUTPUT ...

The script patches ``builtins.open`` only long enough to wrap the one source
file (matched by real path) in a counting proxy.  Every byte returned by the
source file's ``read`` interface is summed -- short reads and repeated reads
count -- and the largest requested read size is recorded.  The CLI runs in a
fresh interpreter process, exactly as an acceptance export process would.

The JSON report is written after ``main`` returns and the process exits with
the CLI's own status (FormatError/OSError are already handled by ``main`` and
produce a return code of 1).
"""
import builtins
import json
import os
import sys

repo_root = os.environ.get('TXS_REPO_ROOT')
if repo_root:
    sys.path.insert(0, repo_root)

source_path = os.path.realpath(sys.argv[1])
count_path = sys.argv[2]
cli_argv = sys.argv[3:]

real_open = builtins.open
report = {'read_bytes': 0, 'max_read_request': 0, 'read_calls': 0}


class CountingSource:
    def __init__(self, handle):
        self._handle = handle

    def read(self, size=-1):
        data = self._handle.read(size)
        if isinstance(data, (bytes, bytearray)):
            report['read_bytes'] += len(data)
            report['read_calls'] += 1
        if isinstance(size, int) and size >= 0:
            report['max_read_request'] = max(report['max_read_request'], size)
        return data

    def __getattr__(self, name):
        return getattr(self._handle, name)

    def __enter__(self):
        self._handle.__enter__()
        return self

    def __exit__(self, exc_type, exc, traceback):
        return self._handle.__exit__(exc_type, exc, traceback)


def counting_open(file, mode='r', *args, **kwargs):
    handle = real_open(file, mode, *args, **kwargs)
    try:
        is_source = os.path.realpath(os.fspath(file)) == source_path
    except (TypeError, ValueError, OSError):
        is_source = False
    if is_source and 'b' in mode:
        return CountingSource(handle)
    return handle


builtins.open = counting_open

from timestamp_xor_series.__main__ import main  # noqa: E402

rc = main(cli_argv)
with real_open(count_path, 'w', encoding='utf-8') as handle:
    json.dump({'rc': rc, **report}, handle)
sys.exit(rc or 0)
