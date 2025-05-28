# Please write your code for the best performing system here ...
import pandas as pd
import numpy as np
import re
import torch
import nltk
import string
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score, accuracy_score
from transformers import BertTokenizer, BertModel, BertConfig, Trainer, TrainingArguments, EarlyStoppingCallback
from transformers import DataCollatorWithPadding
from torch import nn
from torch.utils.data import Dataset
from nltk.corpus import stopwords

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

from bs4 import BeautifulSoup
import re
def clean_text(text):
    text = text.lower()
    text = BeautifulSoup(text, "html.parser").get_text() # remove html tags but keep text
    text = re.sub(r"http\S+", "", text) #removes links
    text = re.sub(r"[^\w\s]", "", text) #remove punctuation and special characters
    # text = re.sub(r"\d+", "", text) #removes digits from the text
    tokens = text.split()
    tokens = [w for w in tokens if w not in stop_words]
    return " ".join(tokens)

df['title'] = df['title'].apply(clean_text)
df['text'] = df['text'].apply(clean_text)

def template_(row):
  text_input=(f"Date: day {row['day']}, month {row['month']}, year {row['year']}. "
              f"Country: {row['country']}. "
              f"Title: {row['title']}. "
              f"Text: {row['text']}")
  return text_input

template_(df.iloc[0])

df["input_text"]=df.apply(template_, axis=1)
df["input_text"]

hazard_encoder = LabelEncoder()
product_encoder = LabelEncoder()
df['hazard_label'] = hazard_encoder.fit_transform(df['hazard-type'])
df['product_label'] = product_encoder.fit_transform(df['product-category'])

# Load model directly
from transformers import AutoTokenizer, AutoModelForMaskedLM

mb_tokenizer = AutoTokenizer.from_pretrained("DataScienceWFSR/modernbert-food-product-category-sr")
# model = AutoModelForMaskedLM.from_pretrained("answerdotai/ModernBERT-base")

#calculating the average number of tokens present in input_text
input_token_lens=[len(mb_tokenizer.encode(i,truncation=False)) for i in df["input_text"]]
avg_input_token_len=sum(input_token_lens)/len(input_token_lens)
max_input_token_len=max(input_token_lens)
min_input_token_len=min(input_token_lens)
print("max_input_token_len:",max_input_token_len)
print("min_input_token_len:",min_input_token_len)
print("avg_input_token_len:",avg_input_token_len)

count=0
for i in input_token_lens:
  if i>550:
    count+=1
print(count/df.shape[0])


class HazardDataset(Dataset):
    def __init__(self, df, tokenizer):
        self.encodings = tokenizer(list(df['input_text']), truncation=True, padding=True, max_length=550)
        self.hazard_labels = list(df['hazard_label'])
        self.product_labels = list(df['product_label'])

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor([self.hazard_labels[idx], self.product_labels[idx]])
        return item

    def __len__(self):
        return len(self.hazard_labels)

  comb_counts = df.groupby(['hazard_label', 'product_label']).size().reset_index(name='count')

# Keep only those with at least 2 samples
valid_combinations = comb_counts[comb_counts['count'] >= 2][['hazard_label', 'product_label']]

# Filter original df
df_filtered = df.merge(valid_combinations, on=['hazard_label', 'product_label'])


train_df, val_df = train_test_split(
    df_filtered,
    test_size=0.2,
    stratify=df_filtered[['hazard_label', 'product_label']],
    random_state=42
)

train_dataset = HazardDataset(train_df, mb_tokenizer)
val_dataset = HazardDataset(val_df, mb_tokenizer)

import torch
import numpy as np

def compute_class_weights(labels, num_classes):
    counts = np.bincount(labels, minlength=num_classes)
    weights = 1. / (counts + 1e-5)  # Avoid division by zero
    weights = weights / weights.sum()  # Normalize
    return torch.tensor(weights, dtype=torch.float)
hazard_label_array = df_filtered['hazard_label'].values
product_label_array = df_filtered['product_label'].values

# Determine the number of unique classes
num_hazards = len(hazard_encoder.classes_)
num_products = len(product_encoder.classes_)

hazard_class_weights = compute_class_weights(hazard_label_array, num_hazards)
product_class_weights = compute_class_weights(product_label_array, num_products)

from transformers import AutoModel
class MBClassifier(nn.Module):
  def __init__(self,hazard_class_weights,product_class_weights,model_name="DataScienceWFSR/modernbert-food-product-category-sr",num_hazards=10,num_products=10):
    super().__init__()
    self.bert=AutoModel.from_pretrained(model_name)
    self.dropout=nn.Dropout(0.3)
    hidden_size = self.bert.config.hidden_size
    self.hazard_classifier=nn.Linear(hidden_size, num_hazards)
    self.product_classifier = nn.Linear(hidden_size, num_products)
    self.hazard_class_weights = hazard_class_weights.to(self.bert.device)
    self.product_class_weights = product_class_weights.to(self.bert.device)

  def forward(self,input_ids,attention_mask=None,labels=None):
    output = self.bert(input_ids=input_ids, attention_mask=attention_mask)
    cls_token = output.last_hidden_state[:, 0, :]
    cls_token = self.dropout(cls_token)
    hazard_logits = self.hazard_classifier(cls_token)
    product_logits = self.product_classifier(cls_token)
    if labels is not None:
      labels = labels.to(self.bert.device)
      hazard_loss = nn.CrossEntropyLoss(weight=self.hazard_class_weights)(hazard_logits, labels[:, 0])
      product_loss = nn.CrossEntropyLoss(weight=self.product_class_weights)(product_logits, labels[:, 1])
      return {'loss': hazard_loss + product_loss, 'logits': (hazard_logits, product_logits)}

    else:
      return {'logits': (hazard_logits, product_logits)}


from transformers import AutoModel
from torch import nn
import torch 

class MBClassifier(nn.Module):
  def __init__(self,hazard_class_weights,product_class_weights,model_name="DataScienceWFSR/modernbert-food-product-category-sr",num_hazards=10,num_products=10):
    super().__init__()
    self.bert=AutoModel.from_pretrained(model_name)
    self.dropout=nn.Dropout(0.3)
    hidden_size = self.bert.config.hidden_size
    self.hazard_classifier=nn.Linear(hidden_size, num_hazards)
    self.product_classifier = nn.Linear(hidden_size, num_products)

    device = self.bert.device if torch.cuda.is_available() else torch.device("cpu")
    self.hazard_class_weights = hazard_class_weights.to(device)
    self.product_class_weights = product_class_weights.to(device)

  def forward(self, input_ids, attention_mask=None, labels=None):
      output = self.bert(input_ids=input_ids, attention_mask=attention_mask)
      cls_token = output.last_hidden_state[:, 0, :]
      cls_token = self.dropout(cls_token)
      hazard_logits = self.hazard_classifier(cls_token)
      product_logits = self.product_classifier(cls_token)

      if labels is not None:
          device = hazard_logits.device  
          labels = labels.to(device)     
          self.hazard_class_weights=self.hazard_class_weights.to(device)
          # print(self.hazard_class_weights.device)
          self.product_class_weights=self.product_class_weights.to(device)
          hazard_loss = nn.CrossEntropyLoss(weight=self.hazard_class_weights)(hazard_logits, labels[:, 0])
          product_loss = nn.CrossEntropyLoss(weight=self.product_class_weights)(product_logits, labels[:, 1])

          return {'loss': hazard_loss + product_loss, 'logits': (hazard_logits, product_logits)}
      else:
          return {'logits': (hazard_logits, product_logits)}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

mb_model = MBClassifier(
    num_hazards=len(hazard_encoder.classes_),
    num_products=len(product_encoder.classes_),
    hazard_class_weights=hazard_class_weights.to(device), 
    product_class_weights=product_class_weights.to(device) 


training_args = TrainingArguments(
    output_dir="./results",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=30,
    weight_decay=0.01,
    load_best_model_at_end=True,
    metric_for_best_model="eval_f1",
    logging_dir="./logs",
    optim="adamw_torch",
    logging_strategy="epoch",
    report_to=[],
    fp16=True,
    lr_scheduler_type="cosine",
    save_total_limit=2,
    save_safetensors=False
)

from sklearn.metrics import f1_score, accuracy_score
import numpy as np

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    hazard_logits, product_logits = logits
    hazard_preds = np.argmax(hazard_logits, axis=1)
    product_preds = np.argmax(product_logits, axis=1)
    hazard_true = labels[:, 0]
    product_true = labels[:, 1]

    f1_hazard = f1_score(hazard_true, hazard_preds, average="macro")
    f1_product = f1_score(product_true, product_preds, average="macro")

    return {
        "f1_hazard": f1_hazard,
        "f1_product": f1_product,
        "acc_hazard": accuracy_score(hazard_true, hazard_preds),
        "acc_product": accuracy_score(product_true, product_preds),
        "eval_f1": (f1_hazard + f1_product) / 2  #for model selection
    }

trainer = Trainer(
    model=mb_model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    tokenizer=mb_tokenizer,
    data_collator=DataCollatorWithPadding(mb_tokenizer),
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=5)],

)

trainer.train()
