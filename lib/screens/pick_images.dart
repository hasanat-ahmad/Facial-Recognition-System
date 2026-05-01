import 'dart:io';
import 'dart:math';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';
import 'package:image/image.dart' as imglib;
import 'package:image_picker/image_picker.dart';
import 'package:tflite_flutter/tflite_flutter.dart';

class PickImages extends StatefulWidget {
  const PickImages({super.key});

  @override
  State<PickImages> createState() => _PickImagesState();
}

class _PickImagesState extends State<PickImages> {
  List<Map<String, dynamic>> registered =
      []; // Each: {'file': File, 'name': String, 'embedding': List<double>}
  List<Map<String, dynamic>> attendances =
      []; // Each: {'name': String, 'time': DateTime}
  String text = '';
  bool isLoading = false;
  Interpreter? _interpreter;
  final FaceDetector _faceDetector = FaceDetector(
    options: FaceDetectorOptions(
      enableContours: false,
      enableLandmarks: false,
      enableClassification: false,
      enableTracking: false,
      performanceMode: FaceDetectorMode.accurate,
    ),
  );

  @override
  void initState() {
    super.initState();
    _loadModel();
  }

  Future<void> _loadModel() async {
    try {
      _interpreter = await Interpreter.fromAsset('assets/mobilefacenet.tflite');
      setState(() {
        text = 'Model loaded successfully';
      });
    } catch (e) {
      setState(() {
        text = 'Failed to load model: $e';
      });
    }
  }

  Future<List<double>?> _getEmbedding(File imageFile) async {
    final inputImage = InputImage.fromFile(imageFile);
    final faces = await _faceDetector.processImage(inputImage);

    if (faces.isEmpty) {
      return null; // No face detected
    }

    // Assume first face
    final face = faces.first;
    final img = imglib.decodeImage(await imageFile.readAsBytes())!;

    // Crop the face
    final cropped = imglib.copyCrop(
      img,
      x: face.boundingBox.left.toInt(),
      y: face.boundingBox.top.toInt(),
      width: face.boundingBox.width.toInt(),
      height: face.boundingBox.height.toInt(),
    );

    // Resize to 112x112
    final resized = imglib.copyResize(cropped, width: 112, height: 112);

    // Normalize: (pixel / 127.5) - 1
    final input = Float32List(1 * 112 * 112 * 3);
    int pixelIndex = 0;
    for (int y = 0; y < 112; y++) {
      for (int x = 0; x < 112; x++) {
        final pixel = resized.getPixel(x, y);
        int r;
        int g;
        int b;
        // If the returned pixel is an imglib.Pixel, use its r/g/b fields;
        // otherwise convert the pixel representation to an int and extract channels.
        r = pixel.r.toInt();
        g = pixel.g.toInt();
        b = pixel.b.toInt();
        input[pixelIndex++] = (r / 127.5) - 1.0;
        input[pixelIndex++] = (g / 127.5) - 1.0;
        input[pixelIndex++] = (b / 127.5) - 1.0;
      }
    }

    final output = Float32List(1 * 192).reshape([1, 192]);

    _interpreter!.run(input.reshape([1, 112, 112, 3]), output);

    return output[0];
  }

  double _euclideanDistance(List<double> emb1, List<double> emb2) {
    double distance = 0.0;
    for (int i = 0; i < emb1.length; i++) {
      double diff = emb1[i] - emb2[i];
      distance += diff * diff;
    }
    return sqrt(distance);
  }

  Future<String?> _getNameFromDialog() async {
    final TextEditingController controller = TextEditingController();
    return showDialog<String>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: const Text('Enter Name'),
        content: TextField(controller: controller, autofocus: true),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(ctx),
            child: const Text('Cancel'),
          ),
          TextButton(
            onPressed: () => Navigator.pop(ctx, controller.text),
            child: const Text('OK'),
          ),
        ],
      ),
    );
  }

  Future<void> _registerFace(ImageSource source) async {
    if (_interpreter == null) {
      setState(() {
        text = 'Model not loaded yet';
      });
      return;
    }
    final picker = ImagePicker();
    final XFile? image = await picker.pickImage(source: source);
    if (image == null) return;
    File file = File(image.path);
    setState(() {
      isLoading = true;
      text = 'Processing image...';
    });
    try {
      final embedding = await _getEmbedding(file);
      if (embedding == null) {
        setState(() {
          text = 'No face detected';
        });
        return;
      }
      String? name = await _getNameFromDialog();
      if (name == null || name.isEmpty) return;
      setState(() {
        registered.add({'file': file, 'name': name, 'embedding': embedding});
        text = 'Registered $name';
      });
    } catch (e) {
      setState(() {
        text = 'Error: $e';
      });
    } finally {
      setState(() {
        isLoading = false;
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('Facial Recognition Attendance'),
        backgroundColor: Colors.deepPurple,
      ),
      body: SingleChildScrollView(
        child: Padding(
          padding: const EdgeInsets.all(16.0),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              const Center(
                child: Text(
                  'Register faces and mark attendance',
                  style: TextStyle(fontSize: 24, fontWeight: FontWeight.bold),
                ),
              ),
              const SizedBox(height: 20),
              Column(
                children: [
                  ElevatedButton.icon(
                    icon: const Icon(Icons.camera_alt),
                    label: const Text('Register from Camera'),
                    onPressed: () => _registerFace(ImageSource.camera),
                    style: ElevatedButton.styleFrom(
                      backgroundColor: Colors.deepPurple,
                      foregroundColor: Colors.white,
                      minimumSize: const Size(double.infinity, 50),
                    ),
                  ),
                  const SizedBox(height: 10),
                  ElevatedButton.icon(
                    icon: const Icon(Icons.photo_library),
                    label: const Text('Register from Gallery'),
                    onPressed: () => _registerFace(ImageSource.gallery),
                    style: ElevatedButton.styleFrom(
                      backgroundColor: Colors.deepPurple,
                      foregroundColor: Colors.white,
                      minimumSize: const Size(double.infinity, 50),
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 20),
              if (registered.isNotEmpty)
                Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    const Text(
                      'Registered Persons:',
                      style: TextStyle(
                        fontSize: 18,
                        fontWeight: FontWeight.bold,
                      ),
                    ),
                    const SizedBox(height: 10),
                    GridView.builder(
                      shrinkWrap: true,
                      physics: const NeverScrollableScrollPhysics(),
                      gridDelegate:
                          const SliverGridDelegateWithFixedCrossAxisCount(
                        crossAxisCount: 2,
                        childAspectRatio: 3 / 2,
                        crossAxisSpacing: 10,
                        mainAxisSpacing: 10,
                      ),
                      itemCount: registered.length,
                      itemBuilder: (ctx, i) => Card(
                        elevation: 2,
                        child: Column(
                          mainAxisAlignment: MainAxisAlignment.center,
                          children: [
                            Text(
                              registered[i]['name'],
                              style: const TextStyle(
                                fontWeight: FontWeight.bold,
                              ),
                            ),
                            const SizedBox(height: 5),
                            Image.file(
                              registered[i]['file'],
                              height: 50,
                              width: 50,
                              fit: BoxFit.cover,
                            ),
                          ],
                        ),
                      ),
                    ),
                  ],
                ),
              const SizedBox(height: 20),
              ElevatedButton.icon(
                icon: const Icon(Icons.check_circle),
                label: const Text('Mark Attendance'),
                onPressed: isLoading
                    ? null
                    : () async {
                        if (_interpreter == null) {
                          setState(() {
                            text = 'Model not loaded yet';
                          });
                          return;
                        }
                        if (registered.isEmpty) {
                          setState(() {
                            text = 'No registered faces yet';
                          });
                          return;
                        }
                        setState(() {
                          isLoading = true;
                          text = 'Processing...';
                        });
                        try {
                          final picker = ImagePicker();
                          final XFile? image = await picker.pickImage(
                            source: ImageSource.camera,
                          );
                          if (image == null) {
                            setState(() {
                              text = 'No image selected';
                            });
                            return;
                          }
                          File newFile = File(image.path);
                          final newEmbedding = await _getEmbedding(newFile);
                          if (newEmbedding == null) {
                            setState(() {
                              text = 'No face detected';
                            });
                            return;
                          }

                          String? matchedName;
                          double minDist = double.infinity;
                          const threshold = 1.0; // Adjust based on testing

                          for (var reg in registered) {
                            final dist = _euclideanDistance(
                              newEmbedding,
                              reg['embedding'],
                            );
                            if (dist < minDist) {
                              minDist = dist;
                              matchedName = reg['name'];
                            }
                          }

                          if (minDist < threshold && matchedName != null) {
                            setState(() {
                              text = 'Attendance marked for $matchedName';
                              attendances.add({
                                'name': matchedName,
                                'time': DateTime.now(),
                              });
                            });
                          } else {
                            setState(() {
                              text = 'Unknown person';
                            });
                          }
                        } catch (e) {
                          setState(() {
                            text = 'Error: $e';
                          });
                        } finally {
                          setState(() {
                            isLoading = false;
                          });
                        }
                      },
                style: ElevatedButton.styleFrom(
                  backgroundColor: Colors.green,
                  foregroundColor: Colors.white,
                  minimumSize: const Size(double.infinity, 50),
                ),
              ),
              const SizedBox(height: 20),
              if (isLoading) const Center(child: CircularProgressIndicator()),
              Text(
                text.isEmpty ? 'No response yet' : text,
                style: const TextStyle(fontSize: 16),
              ),
              const SizedBox(height: 20),
              if (attendances.isNotEmpty)
                Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    const Text(
                      'Attendance Logs:',
                      style: TextStyle(
                        fontSize: 18,
                        fontWeight: FontWeight.bold,
                      ),
                    ),
                    const SizedBox(height: 10),
                    ListView.builder(
                      shrinkWrap: true,
                      physics: const NeverScrollableScrollPhysics(),
                      itemCount: attendances.length,
                      itemBuilder: (ctx, i) => Card(
                        child: ListTile(
                          title: Text(attendances[i]['name']),
                          subtitle: Text(attendances[i]['time'].toString()),
                        ),
                      ),
                    ),
                  ],
                ),
            ],
          ),
        ),
      ),
    );
  }

  @override
  void dispose() {
    _interpreter?.close();
    _faceDetector.close();
    super.dispose();
  }
}
