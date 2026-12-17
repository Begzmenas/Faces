# Third-party components

The bootstrap includes CPython 3.12.10, Tcl/Tk 8.6, OpenSSL 3, Windows runtime components and the PyInstaller 6.22.3 bootloader. See [Python and bundled libraries](notices/Python.txt), [Tk](notices/Tk.txt), [OpenSSL](notices/OpenSSL.txt) and [PyInstaller, including its bootloader exception](notices/PyInstaller.txt). Microsoft runtime components remain subject to the applicable Microsoft distribution terms.

Python packages are installed separately. See windows.lock for exact versions and wheel hashes; consult each installed distribution's METADATA and licence files. In particular, [PyQt6](https://www.riverbankcomputing.com/software/pyqt/intro) is offered under GPLv3 or a commercial licence; Qt has its own licensing conditions. Private academic access is not a blanket redistribution licence. Review obligations before widening distribution.

## Downloads (not embedded in the EXE or ZIP)

The exact evaluated assets are identified by size and SHA-256 in models.json. The upstream paths in setup_models.py may move; different bytes require review, not automatic acceptance.

- [OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), March 2023 ONNX face detector. See the model directory's MIT licence.
- [Google MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker), float16 task bundle. Review the model card and applicable Google terms separately from the Apache-2.0 MediaPipe library.
- [dima806 face obstruction image detection](https://huggingface.co/dima806/face_obstruction_image_detection), Apache-2.0 according to the model card. The two configurations and Safetensors weights form one pinned set.
- [DeepFace](https://github.com/serengil/deepface) (MIT library), [v1.0 weight release](https://github.com/serengil/deepface_models/releases/tag/v1.0): Facenet512, age, gender and facial expression. The wrapper's licence does not confer rights to all weights or underlying datasets. Check each original model's terms before reuse, particularly for commercial purposes. No model redistribution rights are asserted.
- [Ollama](https://github.com/ollama/ollama) and optional [Qwen3 4B Instruct 2507 Q4_K_M](https://ollama.com/library/qwen3:4b-instruct-2507-q4_K_M) (Apache-2.0 model). Ollama handles its own store and registry verification; the launcher checks the installed tag, not a separately pinned model digest.

