# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import threading

# MuPDF is not thread-safe, even across documents. All Docling native access
# uses this reentrant lock, including Office renderers and character geometry.
pymupdf_lock = threading.RLock()
