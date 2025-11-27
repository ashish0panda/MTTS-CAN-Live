---
title: Real-Time Heart Rate Detection
emoji: ❤️
colorFrom: pink
colorTo: red
sdk: docker
app_port: 7860
---

# Real-Time Heart Rate Detection from Facial Video

This project implements a real-time heart rate (BPM) detection system that analyzes a live video feed from a webcam. It uses a sophisticated deep learning model to detect subtle photoplethysmography (PPG) signals from a person's face and translates them into an accurate BPM reading.

## Paper Credit

This application is based on the research presented in the following paper:

- **Title:** Multi-Task Temporal Shift Attention Networks for On-Device Contactless Vitals Measurement
- **Authors:** Xin Liu, Josh Fromm, Shwetak Patel, Daniel McDuff
- **Publication:** NeurIPS 2020
- **Paper Link:** <https://papers.nips.cc/paper/2020/file/e1228be46de6a0234ac22ded31417bc7-Paper.pdf>

## Live Demo - https://huggingface.co/spaces/ashishSitu/MTTS-CAN
## Project Overview

This implementation focuses on a practical, real-time application of the concepts from the research paper. Key features and improvements include:

*   **Live BPM Calculation:** The system processes a live webcam feed to calculate BPM in real-time.
*   **Enhanced Stability and Accuracy:** The BPM calculation has been significantly improved with several key features:
    *   **Hybrid Time/Frequency Analysis:** Primarily uses time-domain peak detection for accuracy in short windows, with a robust FFT-based fallback.
    *   **Advanced Signal Filtering:** A high-order bandpass filter effectively isolates the heart rate signal from noise.
    *   **Strict Fluctuation Control:** A stability window ensures the BPM reading remains stable, fluctuating only within a `+/-2.0` range to prevent erratic jumps.
*   **Real-Time Face Detection:** To prevent false readings, the system uses an OpenCV Haar Cascade classifier to ensure a face is present before performing any calculations. If no face is detected, the BPM output resets to zero.
*   **Web-Based User Interface:** A simple web interface, powered by Tornado, displays the live camera feed and the calculated BPM.
