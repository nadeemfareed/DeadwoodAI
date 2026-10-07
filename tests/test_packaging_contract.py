from pathlib import Path

def test_publication_files_present():
    assert Path('README.md').exists()
    assert Path('CITATION.cff').exists()
    assert Path('CHANGELOG.md').exists()
    assert Path('CONTRIBUTING.md').exists()
    assert Path('SECURITY.md').exists()
    assert Path('THIRD_PARTY_NOTICES.md').exists()
    assert Path('RELEASE_CHECKLIST.md').exists()
    assert Path('.github/workflows/ci.yml').exists()
