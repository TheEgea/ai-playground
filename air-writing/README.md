# Air writing

Draw a digit in the air with your index finger. MediaPipe follows your hand through the webcam, and the small neural network of the *Draw a digit* demo reads what you drew. Interface in English and Spanish, light and dark. Without a camera, draw with the mouse or a finger.

## Run it

The camera only works on `localhost` or over HTTPS, so serve the folder:

```
python serve.py
```

and open <http://localhost:8000>. Opening `index.html` as a file works for mouse drawing only.

To try it from another device on your network you need HTTPS (a self-signed certificate will do):

```
openssl req -x509 -newkey rsa:2048 -nodes -days 30 -subj "/CN=demo" -keyout key.pem -out cert.pem
python serve.py --host 0.0.0.0 --cert cert.pem --key key.pem
```

## How to draw

- Show one hand. **Pinch** (thumb and index together) to put the pen down, move, open the fingers to lift it.
- For digits with several strokes, pinch again while the bar at the top is running. After 3 seconds a new pinch starts a new digit.

## Privacy

The video is processed in the browser. It is not uploaded or recorded. The page's Content Security Policy only allows connections to its own origin, and the checks record no request to any other site. MediaPipe's notice (`vendor/mediapipe/NOTICE`) says its Tasks APIs collect usage metrics; with this policy the page could not send them anywhere else.

## The network

`model.js` is generated: weights, forward pass and stroke preprocessing are copied from `../draw-a-digit/index.html`. After retraining that demo:

```
python tools/update_model.py
```

It was trained on MNIST (pen on paper), so digits drawn in the air are harder than its test accuracy suggests.

## Checks

```
pip install websocket-client
python check.py
```

Headless Chrome, real clicks and drags, simulated hand landmarks for the gesture logic, and a **fake camera** that plays a video built from two Wikimedia Commons photos ([OK gesture](https://commons.wikimedia.org/wiki/File:Gebaar_-_Okay.JPG), CC BY-SA 4.0; [open hand](https://commons.wikimedia.org/wiki/File:A_hand.jpg), CC0). The photos are downloaded into `test-media/` and are not part of this repository.

**Not tested:** a real webcam with a live hand, or a phone. The pinch thresholds and smoothing may need tuning there.

## Third-party

MediaPipe Tasks Vision and the hand landmarker model, by Google, Apache License 2.0 (`vendor/mediapipe/LICENSE`, `NOTICE`), copied here so that nothing is loaded from a CDN.
