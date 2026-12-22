from pathlib import Path

import pytest
from pymilvus.bulk_writer.file_utils import FileUtils


class TestProcessLocalPath:
    def test_single_file_returns_itself_and_its_size(self, tmp_path):
        target = tmp_path / "rows.json"
        target.write_text("0123456789")

        paths, size = FileUtils.process_local_path(str(target))

        assert paths == [str(target)]
        assert size == 10

    def test_directory_returns_every_file_below_it(self, tmp_path):
        (tmp_path / "a.json").write_text("aa")
        nested = tmp_path / "nested"
        nested.mkdir()
        (nested / "b.json").write_text("bbb")
        deeper = nested / "deeper"
        deeper.mkdir()
        (deeper / "c.json").write_text("c")

        paths, size = FileUtils.process_local_path(str(tmp_path))

        assert sorted(paths) == sorted(
            [
                str((tmp_path / "a.json").resolve()),
                str((nested / "b.json").resolve()),
                str((deeper / "c.json").resolve()),
            ]
        )
        assert size == 6

    def test_directory_paths_are_absolute_even_when_given_relative(self, tmp_path, monkeypatch):
        (tmp_path / "part-0.parquet").write_text("xx")
        monkeypatch.chdir(tmp_path)

        paths, size = FileUtils.process_local_path(".")

        assert paths == [str((tmp_path / "part-0.parquet").resolve())]
        assert Path(paths[0]).is_absolute()
        assert size == 2

    def test_empty_directory_returns_nothing(self, tmp_path):
        assert FileUtils.process_local_path(str(tmp_path)) == ([], 0)

    def test_missing_path_raises_with_the_path_in_the_message(self, tmp_path):
        missing = tmp_path / "does-not-exist"

        with pytest.raises(ValueError, match=str(missing)):
            FileUtils.process_local_path(str(missing))

    def test_size_adds_up_across_subdirectories(self, tmp_path):
        for index in range(4):
            folder = tmp_path / f"part-{index}"
            folder.mkdir()
            (folder / "data.bin").write_bytes(b"x" * (index + 1))

        paths, size = FileUtils.process_local_path(str(tmp_path))

        assert len(paths) == 4
        assert size == 1 + 2 + 3 + 4
