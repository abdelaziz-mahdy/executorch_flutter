import 'dart:math' as math;
import 'dart:ui';

/// Maps coordinates of a letterboxed model input back onto the original image.
///
/// YOLO preprocessing scales the image to fit the model's input and pads the
/// rest, so the model's coordinates, normalized to that input, include the
/// padding.
class Letterbox {
  Letterbox({required Size imageSize, required Size inputSize})
    : _fraction = _imageFraction(imageSize, inputSize);

  /// How much of the input's width and height the image covers.
  final Size _fraction;

  static Size _imageFraction(Size image, Size input) {
    final scale = math.min(
      input.width / image.width,
      input.height / image.height,
    );
    return Size(
      image.width * scale / input.width,
      image.height * scale / input.height,
    );
  }

  /// Converts a rectangle normalized to the model's input into one normalized
  /// to the image.
  Rect toImage(Rect rect) => Rect.fromLTWH(
    (rect.left - (1 - _fraction.width) / 2) / _fraction.width,
    (rect.top - (1 - _fraction.height) / 2) / _fraction.height,
    rect.width / _fraction.width,
    rect.height / _fraction.height,
  );
}
