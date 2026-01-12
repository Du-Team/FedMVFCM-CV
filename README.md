# FedMVFCM-CV

## Project Structure

```
FedMVFCM-CV/
├── federated_multiview_fcm.py  # Core algorithm implementation
├── trainer.py
├── utils/
│   └── data_utils.py           # Data processing tool
├── datasets/
├── main.py
├── requirements.txt
└── README.md
```

## Requirements

```bash
pip install -r requirements.txt
```

## Start Examples

```bash
python main.py --dataset handwritten  --num_clients 5 --num_clusters 10 --global_rounds 100 --fuzzy_index 1.3 --local_learning_rate 0.1 --server_learning_rate 0.2 --is_iid --num_runs 20
```

```bash
python main.py --dataset handwritten  --num_clients 5 --num_clusters 10 --global_rounds 100 --fuzzy_index 1.3 --local_learning_rate 0.1 --server_learning_rate 0.2 -num_runs 20
```

For more related researches, please visit my homepage: https://dumingjing.github.io/. For data and discussion, please message Mingjing Du (杜明晶@江苏师范大学): [dumj@jsnu.edu.cn](mailto:dumj@jsnu.edu.cn).