# Project Structure


ShiftGuard/

├── configs/
│   └── model.yaml


├── data/
│   └── sample.json


├── src/

│   ├── model_loader.py

│   ├── hidden_state.py

│   ├── safety_shift.py

│   ├── classifier.py

│   └── evaluate.py


├── scripts/

│   ├── extract_features.py

│   └── train_detector.py


├── requirements.txt

└── README.md



## 文件功能


model_loader.py

负责：
- 加载LLM
- tokenizer


hidden_state.py

负责：
- forward
- 获取指定层hidden state


safety_shift.py

负责：

计算：

delta_h = h_attack - h_clean


classifier.py

负责：

- Logistic Regression
- sklearn训练


evaluate.py

负责：

输出：

Accuracy
F1
AUROC