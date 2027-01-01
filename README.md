# Home First

A daily five-round guessing game that funds animal rescue. Work in progress for the Kaggle hackathon "PetFinder.my - AI Fur Good".

Play: https://taka52208-glitch.github.io/home-first/

1. Compare two fictional pets and pick the one more likely to have a home within 30 days.
2. After five rounds, a sponsor pays 1.5 cents for the session. The player pays nothing. Forty games fill one bowl, and players can also give $4.80 for eight bowls. The sponsor and all payments are simulated in this demo.
3. The money goes to the pet with the longest predicted wait of the day.

Rescuers can also enter a new listing, with its first photo if they like, and see its predicted chance. The photo is read on the device and never uploaded.

## Model

LightGBM, 140 small trees, trained on 11,565 past PetFinder.my listings of single pets. It runs in the browser (34 KB), so there is no inference server. When a rescuer adds a photo, a second LightGBM also reads features from a frozen DINOv2 small model (about 40 MB, loaded only then).

| 5-fold validation, no rescuer in both train and test | 13 facts + photo (rescuer form) | 13 facts (game) | Age only |
|---|---|---|---|
| AUC, home within 30 days | 0.711 | 0.689 | 0.618 |

Predicted chances are within 3 points of the real rate in all ten deciles (4 points with the photo). On 40 real photos the browser result differed from the full model by 1.5 points at the median and 4.3 at most.

On real past listings the model has never seen (Kaggle notebook run):

- The favourite was home first in 84% of round-one style pairs and 60% of round-five style pairs, so the rounds do get harder.
- Of the pets it would choose for the daily money (the longest predicted wait of ten), 51% had no home after 100 days. A random pick gives 27% and the oldest of ten gives 37%.

`notebook/cells.py` holds the full analysis and `notebook/build.py` turns it into the Kaggle notebook.

The results are patterns, not causes. The pets in the game are fictional, so an answer is the model's estimate, not the outcome of a real animal.

## Money

`node economics.mjs` prints the estimate per 1,000 monthly players:

| Scenario | Sponsor | Gifts after card fees | Hosting | Net per month |
|---|---|---|---|---|
| Low | $7 | $4 | $0.07 | $11 |
| Base | $42 | $23 | $0.09 | $65 |
| High | $160 | $74 | $0.12 | $233 |

Ad prices ($1.80 to $4.00 per 1,000 views in Malaysia) and the 1.6% giving ceiling come from published secondary sources. Sessions per player, sponsor fill, gift size and hosting prices are our assumptions.

## Abuse

A session counts for the sponsor only if its answer times look human. A sponsor is never charged more than a daily cap. On synthetic sessions the check stops instant and fixed-timer bots, but a bot that copies human timing passes. The check runs in the browser, so a live version must repeat it on a server and limit sessions per account.

## Run

    node test/core.test.mjs
    node test/fund.test.mjs
    python -m http.server -d site

To retrain, accept the competition rules, download `train.csv` to `data/petfinder-adoption-prediction/train/`, then run `python export_model.py`. Competition data is not included in this repository.

## License

MIT
