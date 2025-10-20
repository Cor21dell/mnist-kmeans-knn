# Digit Recognition with K-Means and k-NN
A Python implementation of handwritten-digit classification using **unsupervised K-Means clustering** and **supervised k-Nearest Neighbors (k-NN)** on the MNIST dataset.  
Originally developed in MATLAB and later translated into Python for reproducibility.

##  Overview
This project demonstrates:
- Training an unsupervised model (K-Means) to learn digit prototypes.  
- Benchmarking against a simple supervised baseline (k-NN).  
- Visualizing learned centroids, track convergence, and detect outliers.  
- Comparing clustering and classification accuracy on MNIST.

## What is MNIST?
MNIST is a large universal database of handwritten digits ranging from 0-9, commonly used for image processing and machine learning models. That being said, this project explores implementations of two algorithms used leearn these digits.

## Project Structure
```
mnist-clustering-knn/
│
├── data/
│   ├── mnist_train_1500.csv
│   └── mnist_test_200_woutliers.csv
│
├── src/
│   └── mnist_kmeans_knn.py
│
├── notebooks/
│   └── analysis.ipynb
│
├── README.md
├── requirements.txt
├── LICENSE
└── .gitignore
```
## Installation & Setup
Clone the repository:
```bash
git clone https://github.com/<your-username>/mnist-clustering-knn.git
cd mnist-clustering-knn
```
Create a virtual environment and install dependencies:
```bash
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
``` 

## How to Use
Run the main script:
```bash
python src/mnist_kmeans_knn.py
```
Or explore the interactive notebook:
```bash
jupyter notebook notebooks/analysis.ipynb
```

## Results
| Model | Type | Accuracy | Notes |
|--------|------|-----------|-------|
| **K-Means** | Unsupervised | ~70 % | Learned centroid prototypes from raw pixels (recognizes patterns based off of clusters that form digit and predicts) |
| **k-NN (k = 6)** | Supervised | ~94 % | Majority vote among nearest neighbors (analyzes the all values assigned to a specific cluster image/digit, chooses number with highest prevelance) |

- K-Means cost converged after ≈ 30 iterations.  
- Outlier detection correctly flagged 11 anomalous test images.  
- Centroid images show clear digit prototypes; some (e.g., “4” vs “9”) overlap slightly.

## Key Concepts
- **K-Means Objective**
  \[
  J = \sum_{i=1}^{N}\|x_i - \mu_{c_i}\|^2
  \]
- **Centroid Labeling**
  Majority vote among digits assigned to each cluster.
- **k-NN Prediction**
  \[
  \hat{y}(x) = \operatorname*{mode}\{y_{(1)},\,y_{(2)},\dots, y_{(k)}\}
  \]

## 🧩 Technologies Used
- Python 3.11 +
- NumPy  
- Matplotlib  
- scikit-learn  
- Jupyter Notebook

##  Future Improvements
- Integration with neural-network feature extractors  
- Streamlit web demo for digit input + prediction  

## Author
**Cordell “CJ” Eddings Jr.**  
Washington University in St. Louis  
Electrical Engineering & Computer Science  
[LinkedIn](https://www.linkedin.com/in/cordell-eddings-jr/)

## License
Released under the MIT License.

---

---

### requirements.txt
```
numpy
matplotlib
scikit-learn
jupyter
```

---

### .gitignore
```
__pycache__/
.venv/
.ipynb_checkpoints/
.DS_Store
*.pyc
```

---

### LICENSE (MIT License)
```
MIT License

Copyright (c) 2025 Cordell Eddings

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the “Software”), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```
