# Print defect monitor

Watches a 3D printer through a webcam and pauses or stops the print when it sees a surface defect. It talks to the printer through OctoPrint.

**[Try it in your browser](https://nirobelias.github.io/eliashossen/lab.html#prints)**

![A 3D printer mid-print with a webcam pointed at the part](docs/cover.jpg)
<sub>Illustration made with Gemini. Not a real photograph.</sub>

This is a new, open implementation of the method in:

> Ashraful Islam, Kazi Shakhaowat Hossain Mony, Shahajada Mahmudul Hasan, Md. Elias Hossen. *Integrating Artificial Intelligence and IoT in Automation of a Manufacturing Device.* International Conference on Mechanical, Industrial and Materials Engineering (ICMIME 2022), RUET, Rajshahi, Bangladesh. [Paper](https://www.researchgate.net/publication/417273188_Integrating_Artificial_Intelligence_and_IoT_in_Automation_of_a_Manufacturing_Device)

It is not the code or the model from the paper. The paper trained on about 350 photos of real defective prints. Those are not public, so this model was trained only on generated pictures. **It is not yet reliable on real photographs.** See the results below.

## How it follows the paper

| In the paper | Here |
|---|---|
| Raspberry Pi 3, OctoPrint, Logitech C270 webcam | Any computer that can reach OctoPrint's API and webcam snapshot |
| G-code uploaded and printed without an operator | `python watch.py --url ... --upload part.gcode --start` |
| A picture every 5 seconds | `--every 5` (the default) |
| Background removed, then the part compared with the trained model | `--empty empty_bed.jpg` ignores anything that was already there |
| One class, "defective" | The same. Under-extrusion, over-extrusion, layer shift, blobs and stringing are generated for training |
| Printer shut down when the score is over 0.3 | `--action cancel` stops the print and turns the heaters off. The default is `pause`, so a false alarm costs nothing |

Two choices differ from the paper, and both can be set back:

- **0.5 instead of 0.3.** On generated pictures, 0.3 stopped half of the good prints (below). Use `--conf 0.3` for the paper's setting.
- **Two bad pictures out of three before acting,** so one odd frame does not end a print. Use `--need 1 --window 1` for the paper's rule.

## Results

**On generated pictures** it has not seen (`python evaluate.py`, all numbers in [`docs/results.json`](docs/results.json)):

| Stop when the score is above | Defects caught | Good prints stopped |
|---|---|---|
| 0.3 (the paper's setting) | 96% | 49% |
| 0.5 (the default here) | 86% | 13% |
| 0.6 | 79% | 6% |

At 0.3 it caught all under- and over-extrusion, 99% of layer shifts, 98% of blobs and 85% of stringing.

![Generated test pictures with what the detector found](docs/examples.jpg)

**On realistic photos it does not work yet.** These five pictures were made with Gemini and never used in training. The highest score in the good print (0.47) is about the same as in the defective ones (0.35 to 0.59). It did find the step of the layer shift and the blobs, but it also flags parts of a good print and misses the under-extrusion. Real printers have textures, light and shapes that the generated pictures don't capture.

![Five realistic photos with the detector's highest-scoring box](docs/realistic.jpg)

To make it useful, retrain it with photos from your own printer (below). Until then, use `--action notify` or `pause`, not `cancel`.

## Run it

```
pip install -r requirements.txt
python -m pytest
python watch.py photo.jpg
```

With a printer, create an API key in OctoPrint (Settings, Application Keys), then:

```
export OCTOPRINT_KEY=your-key
python watch.py --url http://octopi.local --action pause
python watch.py --url http://octopi.local --upload part.gcode --start
```

Each check is written to `watch/log.csv`, and every picture with a defect is saved there with the box drawn on it. The key is only sent to OctoPrint, never to the camera address.

To try it without a printer: `python tests/fake_octoprint.py` in one terminal, then `OCTOPRINT_KEY=test python watch.py --url http://127.0.0.1:5000` in another. The fake printer shows a good part for three pictures, then a defect.

## Train on your own photos

```
pip install torch onnx
python train.py --resume models/defect.pt --data my_photos
```

`my_photos/images/*.jpg` and `my_photos/labels/*.txt`, one line per defect: `0 cx cy w h` (all 0 to 1). A photo with no label file is a good print. Real photos are mixed half and half with generated ones. A few hundred photos, as in the paper, should help a lot more than any change to the generator.

## Licence

MIT
