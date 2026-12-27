PIANO OMR: IMAGE -> PRIMITIVE OVERLAY -> MUSICXML

=================================================



This repository adapts two upstream OMR projects into an image-only piano-score workflow:



- Bobo1111111/OMR_layout (https://github.com/Bobo1111111/OMR_layout): full-page OCR, staff layout, and orchestral instrumentation pipeline.

- lattellie/25-omr (https://github.com/lattellie/25-omr): segmentation models, rhythm classifiers, and MusicXML experience for string-quartet OMR.



Our added pipeline detects notehead, stem, and beam, builds their relationships, creates diagnostic overlays, assigns piano staves and natural pitches, and writes a parseable MusicXML draft.





CURRENT SCOPE

-------------

JPG / PNG

   -> 25-omr ONNX segmentation

   -> notehead / stem / beam / experimental flag detection

   -> primitive JSON + diagnostic overlays

   -> piano staff / pitch / basic rhythm inference

   -> conversion JSON + MusicXML



Inference needs only the image. It does not read YOLO annotations, stafflist.pkl, or an OpenAI API key. Dataset annotations are used only for offline evaluation and future fine-tuning. Large input scan directories (e.g., BPSD_score_scan_jpeg/) and batch output folders (e.g., BPSD_result/) are stored externally and excluded from Git tracking via .gitignore.





CLONE

-----

git clone --recurse-submodules https://github.com/sui-weien/OMR.git

cd OMR



If the repository was cloned without submodules:

git submodule update --init --recursive





ENVIRONMENT

-----------

Windows (venv with Python 3.11):

  python -m venv .venv

  .\.venv\Scripts\Activate.ps1

  python -m pip install --upgrade pip

  python -m pip install -r requirements_piano_omr.txt



macOS (conda with Python 3.11):

  conda create -n omr25-311 python=3.11 -y

  conda activate omr25-311

  python -m pip install --upgrade pip

  python -m pip install -r requirements_piano_omr.txt



Verify imports:

  python -c "import torch, cv2, onnxruntime, music21, scipy; print('environment ready')"



Required upstream model files:

  omr/checkpoints/seg_net/model.onnx

  25-omr/training/stemupImg32x32_best.pth

  25-omr/training/stemdownImg32x32_best.pth





RUN THE COMPLETE PIPELINE

-------------------------

Basic usage:

  python image_to_musicxml.py /path/to/score.jpeg --output-dir musicxml_output/score



For a known fallback time signature:

  python image_to_musicxml.py score.jpeg --time-signature 3/4 --output-dir musicxml_output/score



The default mode pairs alternating treble and bass staves as a two-part piano score. Single-staff modes are also available:

  python image_to_musicxml.py score.jpeg --staff-mode treble

  python image_to_musicxml.py score.jpeg --staff-mode bass





PRIMITIVE-ONLY DIAGNOSTICS

--------------------------

python detect_primitives.py /path/to/score.jpeg --output-dir primitive_output/score





OPTIONAL: OCR-ASSISTED DYNAMIC/EXPRESSION TEXT MARKINGS

-------------------------------------------------------

python detect_text_markings.py /path/to/score.jpeg --output-dir text_marking_output/score



Runs OCR (python-doctr, see requirements_ocrt.txt — a separate environment from the main pipeline, since it needs a newer torch) and tags only dynamic_mark (p, f, cresc., sf, ...) and expression_mark (dolce, sempre, poco, ...) words with reasonable confidence. This is conservative by design: validated against real ground truth, pedal markings and fingering numbers were not reliable enough to include (OCR misreads the pedal glyph outright, and mostly fails to even locate the tiny fingering digits), so this step does not attempt them. Output is a {stem}_text_markings.json per page; it is not yet merged into the MusicXML export.





OUTPUTS

-------

- <name>.json

- <name>_overlay.png

- <name>_stems.png

- <name>_beams.png

- <name>_musicxml_overlay.png

- <name>_conversion.json

- <name>.musicxml

- .cache/<name>_segmentation.npz





TESTS

-----

python -m unittest discover -s tests -v





EVALUATION

----------

python detect_primitives.py /path/to/Xia/images --output-dir primitive_output/xia

python evaluate_primitives.py /path/to/Xia primitive_output/xia



On the sparsely annotated Beethoven_Op101-01-07.jpeg page, the current annotated-target recall is:

- notehead: 58 annotated, 58 matched, 100.0% recall

- stem:     58 annotated, 53 matched,  91.4% recall

- beam:     12 annotated, 11 matched,  91.7% recall



These are sparse-label recall values, not full-page precision or F1 scores.





IMPORTANT LIMITATIONS

---------------------

The current MusicXML is a reviewable draft. The new conversion layer does not yet fully recognise:

- key signatures and accidentals;

- printed clef or time-signature changes;

- rests, dots, ties, tuplets, and multiple voices;

- exact barlines and measure boundaries;

- cross-staff notation.



The upstream ONNX and PyTorch model weights have not been retrained in this version. Current accuracy improvements primarily come from staff-spacing normalisation, notehead splitting, Hough-line deduplication, note-guided stem recovery, barline rejection, thick beam-bridge validation, multi-beam separation, and primitive relationship modelling.





DOCUMENTATION

-------------

- Project report: PIANO_OMR_PROJECT_REPORT.md

- Primitive detection and evaluation: PRIMITIVE_DETECTION.md

- Image-to-MusicXML guide: IMAGE_TO_MUSICXML.md





UPSTREAM ACKNOWLEDGEMENT

------------------------

This work is derived from and integrates OMR_layout (https://github.com/Bobo1111111/OMR_layout) and 25-omr (https://github.com/lattellie/25-omr). The 25-omr project states that its segmentation models originate from Oemer (https://github.com/BreezeWhite/oemer). All upstream code and model assets remain subject to their respective original licences.
