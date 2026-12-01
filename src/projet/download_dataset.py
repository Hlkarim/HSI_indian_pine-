import kagglehub

# Download latest version
path = kagglehub.dataset_download("ankitgaidhar/indian-pines-hyperspectral-dataset")

print("Path to dataset files:", path)
