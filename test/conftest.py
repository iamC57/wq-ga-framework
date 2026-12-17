"""Point field-novelty lookups at a small synthetic fixture, so the tests run without the
(account-specific, not distributed) BRAIN field database under references/."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import src.field_novelty as fn  # noqa: E402

fn.FIELD_DATA_PATH = Path(__file__).resolve().parent / "fixtures" / "fields_sample.json"
fn._field_alpha_counts = None
