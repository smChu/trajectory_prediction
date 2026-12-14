"""Run an isolated predictor snapshot with original resource paths."""
import argparse
import cProfile
import importlib.abc
import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
parser = argparse.ArgumentParser()
parser.add_argument('--snapshot', type=Path)
parser.add_argument('--profile', type=Path)
options, remaining = parser.parse_known_args()

if options.snapshot:
    class SnapshotLoader(importlib.abc.Loader):
        def __init__(self, source, real):
            self.source, self.real = source, real
        def create_module(self, spec):
            return None
        def exec_module(self, module):
            module.__file__ = str(self.real)
            exec(compile(self.source.read_bytes(), str(self.real), 'exec'), module.__dict__)

    class SnapshotFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname != 'src' and not fullname.startswith('src.'):
                return None
            relative = Path(*fullname.split('.')[1:])
            package = options.snapshot/relative/'__init__.py'
            if package.is_file():
                source = package
                spec = importlib.util.spec_from_loader(fullname, SnapshotLoader(source, ROOT/'src'/relative/'__init__.py'), is_package=True)
                spec.submodule_search_locations = [str(ROOT/'src'/relative)]
                return spec
            source = options.snapshot/relative.with_suffix('.py')
            if source.is_file():
                return importlib.util.spec_from_loader(fullname, SnapshotLoader(source, ROOT/'src'/relative.with_suffix('.py')))
            raise ImportError(f'Snapshot has no module {fullname}')
    sys.meta_path.insert(0, SnapshotFinder())

from src.dataset import track
args = track.parse_args(remaining)
if options.profile:
    profiler = cProfile.Profile()
    profiler.runcall(track.run, args)
    profiler.dump_stats(options.profile)
else:
    track.run(args)
