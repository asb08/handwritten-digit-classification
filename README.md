Crop.ipynb will use the raw_sheets files with the handwritten numbers and will run the cropfixedac.py file to create a dataset folder.
This dataset folder will contain all of the cropped images along with a labels.csv file.

The process_sheets file will then use Softmax classification with Logistic Regression to train a model to recognise the handwritten digits.

A dataset of 1,200 handwritten digit images across six classes (0–5) is used to train and test the model. Images are converted into numerical pixel features and standardised before classification.

Model performance is evaluated using accuracy, confusion matrices, precision, recall and F1-scores. The project also visualises misclassified examples and examines the predicted probabilities for individual images.
