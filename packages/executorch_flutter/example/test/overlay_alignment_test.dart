// The overlays must land on the image, whatever its aspect ratio.
//
// YOLO inputs are letterboxed (scaled to fit, then padded to a square), so
// their coordinates include the padding. MoveNet and BlazeFace inputs are
// stretched to a square, so theirs map straight onto the image.

import 'dart:typed_data';

import 'package:executorch_flutter_example/models/blazeface_model_definition.dart';
import 'package:executorch_flutter_example/models/face_result.dart';
import 'package:executorch_flutter_example/models/model_definition.dart';
import 'package:executorch_flutter_example/models/model_input.dart';
import 'package:executorch_flutter_example/models/movenet_model_definition.dart';
import 'package:executorch_flutter_example/models/pose_result.dart';
import 'package:executorch_flutter_example/models/yolo_face_model_definition.dart';
import 'package:executorch_flutter_example/models/yolo_pose_model_definition.dart';
import 'package:executorch_flutter_example/processors/yolo_processor.dart'
    show BoundingBox;
import 'package:executorch_flutter_example/renderers/face_detection/face_painter.dart';
import 'package:executorch_flutter_example/renderers/pose_detection/pose_painter.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;
import 'package:material_ui/material_ui.dart';

const _yoloPose = YoloPoseModelDefinition(
  name: 'yolo-pose',
  displayName: '',
  description: '',
  remoteUrl: '',
  inputSize: 640,
);
const _yoloFace = YoloFaceModelDefinition(
  name: 'yolo-face',
  displayName: '',
  description: '',
  remoteUrl: '',
  inputSize: 640,
);
const _moveNet = MoveNetModelDefinition(
  name: 'movenet',
  displayName: '',
  description: '',
  remoteUrl: '',
  inputSize: 192,
);
const _blazeFace = BlazeFaceModelDefinition(
  name: 'blazeface',
  displayName: '',
  description: '',
  remoteUrl: '',
  inputSize: 128,
);

/// A pose whose only visible keypoint is the nose, at ([x], [y]).
PoseDetectionResult _poseAt(double x, double y) => PoseDetectionResult(
  poses: [
    DetectedPose(
      confidence: 1,
      keypoints: [
        PoseKeypoint(type: PoseKeypointType.nose, x: x, y: y, confidence: 1),
      ],
    ),
  ],
);

/// A face with its box at ([x], [y]), a tenth of the input wide and high, and
/// one landmark on the box's top left corner.
FaceDetectionResult _faceAt(double x, double y) => FaceDetectionResult(
  faces: [
    DetectedFace(
      confidence: 1,
      boundingBox: BoundingBox(x: x, y: y, width: 0.1, height: 0.1),
      landmarks: [
        FaceLandmark(
          name: 'nose',
          x: x,
          y: y,
          confidence: 1,
          category: FaceLandmarkCategory.nose,
        ),
      ],
    ),
  ],
);

/// Renders [result] over a [width]x[height] image shown at half size, and
/// returns the overlay's render object.
Future<RenderObject> _pumpOverlay<T>(
  WidgetTester tester,
  ModelDefinition<ModelInput, T> definition,
  T result, {
  required int width,
  required int height,
}) async {
  final bytes = Uint8List.fromList(
    img.encodePng(img.Image(width: width, height: height)),
  );
  await tester.runAsync(() async {
    await tester.pumpWidget(
      MaterialApp(
        home: Center(
          child: SizedBox(
            width: width / 2,
            height: height / 2,
            child: Builder(
              builder: (context) => definition.buildResultRenderer(
                context: context,
                input: ImageBytesInput(bytes),
                result: result,
              ),
            ),
          ),
        ),
      ),
    );
    await precacheImage(
      MemoryImage(bytes),
      tester.element(find.byType(SizedBox).first),
    );
  });
  final overlay = find.byWidgetPredicate(
    (w) =>
        w is CustomPaint &&
        (w.painter is PosePainter || w.painter is FacePainter),
  );
  for (var i = 0; i < 20 && overlay.evaluate().isEmpty; i++) {
    await tester.runAsync(
      () => Future<void>.delayed(const Duration(milliseconds: 10)),
    );
    await tester.pump();
  }
  return tester.renderObject(overlay);
}

void main() {
  // All expected positions are a quarter of the way across and down the image.
  testWidgets('YOLO pose lands on a landscape image', (tester) async {
    // 640x480 is padded by 80 px above and below: (160, 80 + 120) / 640.
    final overlay = await _pumpOverlay(
      tester,
      _yoloPose,
      _poseAt(0.25, 0.3125),
      width: 640,
      height: 480,
    );
    expect(overlay, paints..circle(x: 80, y: 60));
  });

  testWidgets('YOLO pose lands on a portrait image', (tester) async {
    // 480x640 is padded by 80 px left and right.
    final overlay = await _pumpOverlay(
      tester,
      _yoloPose,
      _poseAt(0.3125, 0.25),
      width: 480,
      height: 640,
    );
    expect(overlay, paints..circle(x: 60, y: 80));
  });

  testWidgets('YOLO pose lands on a square image', (tester) async {
    final overlay = await _pumpOverlay(
      tester,
      _yoloPose,
      _poseAt(0.25, 0.25),
      width: 400,
      height: 400,
    );
    expect(overlay, paints..circle(x: 50, y: 50));
  });

  testWidgets('YOLO face box and landmark land on the image', (tester) async {
    final overlay = await _pumpOverlay(
      tester,
      _yoloFace,
      _faceAt(0.25, 0.3125),
      width: 640,
      height: 480,
    );
    // The box is 64x64 px in the model's input, so 32x32 at half size.
    expect(
      overlay,
      paints
        ..rect(rect: const Rect.fromLTWH(80, 60, 32, 32))
        ..circle(x: 80, y: 60),
    );
  });

  testWidgets('MoveNet pose maps straight onto the image', (tester) async {
    final overlay = await _pumpOverlay(
      tester,
      _moveNet,
      _poseAt(0.25, 0.25),
      width: 640,
      height: 480,
    );
    expect(overlay, paints..circle(x: 80, y: 60));
  });

  testWidgets('BlazeFace box maps straight onto the image', (tester) async {
    final overlay = await _pumpOverlay(
      tester,
      _blazeFace,
      _faceAt(0.25, 0.25),
      width: 640,
      height: 480,
    );
    expect(
      overlay,
      paints
        ..rect(rect: const Rect.fromLTWH(80, 60, 32, 24))
        ..circle(x: 80, y: 60),
    );
  });
}
