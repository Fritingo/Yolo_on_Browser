'use strict';

// 20 Pascal VOC classes matching voc/yolov4_tiny.onnx output head (3 * (5 + 20) = 75 channels)
var classes = [
  'aeroplane',
  'bicycle',
  'bird',
  'boat',
  'bottle',
  'bus',
  'car',
  'cat',
  'chair',
  'cow',
  'diningtable',
  'dog',
  'horse',
  'motorbike',
  'person',
  'pottedplant',
  'sheep',
  'sofa',
  'train',
  'tvmonitor',
];

window.VOC_CLASSES = classes;
