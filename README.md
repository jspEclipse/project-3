```
There is a list of dependencies inside requirements.txt

main.py

set MODEL_OUT path to set where you want your model to be stored.

In order change the amount of data(class-balanced) the model is being trained, simply change the slice on line 135.
I have provided what slices I used for my experiments in a comment

To choose which model you want to train, I have commented all of the models at the bottom of the main.py.

by uncommenting the desired model and then putting it through train_model will train the model.
If you want to use the Histogram MLP you will need to use HistDataset instead of SignDataset on lines 141-143

The confusion matrices used for the writeup is located inside confusion_matrix.txt

I have also provided two csv files that were used to organize and evaluate the outputs for my writeup.
```
