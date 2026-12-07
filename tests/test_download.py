from expression_shift import download


def make_source(path, content: bytes, md5: str, size: int | None = None):
    path.write_bytes(content)
    url = f"https://example.org/data/{path.name}"
    return download.Source("t", url, len(content) if size is None else size, md5)


ABC_MD5 = "900150983cd24fb0d6963f7d28e17f72"


def test_filename_is_the_last_url_segment():
    source = download.Source("t", "https://example.org/a/b/file.gz", 1, "x")
    assert source.filename == "file.gz"


def test_a_matching_file_has_no_problems(tmp_path):
    source = make_source(tmp_path / "f.txt", b"abc", ABC_MD5)
    assert download.problems(tmp_path / "f.txt", source) == []


def test_missing_file_wrong_size_and_wrong_checksum_are_reported(tmp_path):
    source = make_source(tmp_path / "f.txt", b"abc", ABC_MD5)
    assert download.problems(tmp_path / "gone.txt", source) == ["missing"]
    bad_size = make_source(tmp_path / "f.txt", b"abc", ABC_MD5, size=4)
    assert "size 3, expected 4" in download.problems(tmp_path / "f.txt", bad_size)[0]
    bad_md5 = make_source(tmp_path / "f.txt", b"abd", ABC_MD5)
    assert download.problems(tmp_path / "f.txt", bad_md5)[0].startswith("md5 ")


def test_fetch_keeps_a_verified_file_without_calling_curl(tmp_path):
    source = make_source(tmp_path / "f.txt", b"abc", ABC_MD5)
    assert download.fetch(source, tmp_path) == tmp_path / "f.txt"


def test_sources_cover_the_five_inputs_with_distinct_file_names():
    names = [source.filename for source in download.SOURCES]
    assert len(set(names)) == 5
    assert all(len(source.md5) == 32 for source in download.SOURCES)
