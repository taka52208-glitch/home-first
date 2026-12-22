# Home First

A daily five-round guessing game that funds animal rescue. Work in progress for the Kaggle hackathon "PetFinder.my - AI Fur Good".

Play: https://taka52208-glitch.github.io/home-first/

1. Compare two fictional pets and pick the one more likely to have a home within 30 days.
2. After five rounds, a sponsor pays for the session. The player pays nothing. The sponsor and the payment are simulated in this demo.
3. The money goes to the pet with the longest predicted wait of the day.

Rescuers can also enter a new listing and see its predicted chance.

## Model

LightGBM, 140 small trees, trained on 11,565 past PetFinder.my listings of single pets. It runs in the browser (34 KB), so there is no inference server.

| 5-fold validation, no rescuer in both train and test | Home First | Age only |
|---|---|---|
| AUC, home within 30 days | 0.687 | 0.617 |

Predicted chances are within about 2 points of the real rate in all ten deciles (`test/metrics.json`).

The results are patterns, not causes. The pets in the game are fictional, so an answer is the model's estimate, not the outcome of a real animal.

## Run

    node test/core.test.mjs
    python -m http.server -d site

To retrain, accept the competition rules, download `train.csv` to `data/petfinder-adoption-prediction/train/`, then run `python export_model.py`. Competition data is not included in this repository.

## License

MIT
