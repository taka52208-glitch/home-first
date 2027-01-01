# Home First

*Five guesses a day. A sponsor feeds the pet that waits the longest.*

**Play:** https://taka52208-glitch.github.io/home-first/
**Code:** https://github.com/taka52208-glitch/home-first
**Notebook:** attached, runs end to end in about two minutes on a GPU

## The problem

A donate button asks for money before it gives anything back. Published benchmarks put giving at about 1.6% of visitors to nonprofit websites [1]. Many of the other 98% like animals too, but their visit raises no gift.

Home First lets those people raise money by playing. Freerice has shown that the idea works: players answer questions and sponsors pay for rice [2]. We bring it to animal rescue, and a model trained on PetFinder.my listings decides what to ask and where the money goes.

## How it works

1. The player sees two pets and picks the one more likely to have a home within 30 days. Only the facts that differ are listed.
2. The game shows the estimated chance for both pets and the facts that made the biggest difference.
3. After five rounds, a sponsor pays 1.5 cents. The player pays nothing. Forty games fill one bowl of food, which we price at $0.60.
4. The money goes to the pet with the longest predicted wait among the day's ten.

Everyone gets the same five pairs each day, so results can be shared and compared. Players who want to do more can give eight bowls for $4.80.

Rescuers have their own tool on the same page. They type in a new listing and see its estimated chance at once. They can also add the first photo, which is read on their own device and never uploaded. Judges can use this form to test the model on fresh inputs.

The pets in the public demo are fictional drawings, because competition data may not be shown to outsiders. On PetFinder.my, live listings would take their place. The game needs only 13 facts from each listing.

## The model

The target is a home within 30 days. We used the 11,565 past listings that offer a single pet. The model is a small LightGBM with 140 trees. We validated with five folds and kept every rescuer entirely in train or in test. A plain random split gives a more flattering score (0.699), so we do not use it.

| Model | AUC | Brier score |
|---|---|---|
| Constant | 0.500 | 0.250 |
| Age only | 0.618 | 0.239 |
| Logistic regression, 13 facts | 0.620 | 0.239 |
| **LightGBM, 13 facts (used)** | **0.689** | **0.223** |
| LightGBM, 20 facts | 0.697 | 0.220 |
| **LightGBM, 13 facts + first photo (rescuer form)** | **0.711** | **0.216** |

AUC here is the game's own question: given one pet that found a home in 30 days and one that did not, how often does the model rank them correctly? Resampling whole rescuers gives a 95% interval of 0.673 to 0.705. The gain over age alone is 0.059 to 0.083. Adding breed, colour and state gains under 0.01, so we kept the version a rescuer can fill in by hand.

**The photo adds a real but modest gain.** A frozen vision model (DINOv2 small) turns the first photo into numbers, and a second LightGBM reads them next to the 13 facts. AUC rises by 0.013 to 0.028 (95% interval). Among ten random pets, the one it ranks last had no home after 100 days 55% of the time, against 51% without the photo. Its percentages were within 4 points of the real rate in every tenth of listings. The game itself uses the 13-fact model, because its pets are drawings.

The browser runs a compressed copy of the vision model. On 40 real photos its answer differed from the full model by 1.5 points at the median and 4.3 at most.

We then tested each job the 13-fact model does in the product, on listings it had not seen.

**It sets the difficulty.** The predicted gap between the two pets shrinks from 36 points in round one to 10 in round five. Among real pairs with those gaps, the favourite was home first 84%, 79%, 72%, 67% and 60% of the time. The rounds do get harder.

**It chooses who gets the money.** We drew ten real pets at random 20,000 times and picked one each time.

| Rule | Chosen pets with no home after 100 days |
|---|---|
| Random pet | 27% |
| Oldest pet | 37% |
| **Model's choice** | **51%** |

**It shows percentages.** We sorted listings into ten groups by predicted chance. The real rate was within 3 points of the prediction in every group.

**Where it is weak.** It is 5 points too hopeful for pets with no photo and 4 points too hopeful for rescuers with a single listing. It ranks pets under six months less well (AUC about 0.62) probably because they are so alike. These are patterns, not causes. The photo score may reflect breed, coat or the picture itself, and we have not tested whether a better photo brings a home sooner. The site says so, and it never suggests skipping neutering or vaccines to improve a number.

## Who pays, and how the money arrives

The main payer is a sponsor, such as a pet food brand. It buys counted games instead of ad views. PetFinder.my invoices the sponsor each month and passes the money to the shelter or rescuer caring for each day's chosen pet. The second payer is the player who chooses to give.

We price a game at 1.5 cents: five sponsored views at $3 per 1,000. One published guide puts Facebook ads in Malaysia at $1.80 to $4.00 per 1,000 views [3]. No sponsor has agreed to this price yet.

| Per 1,000 monthly players | Low | Base | High |
|---|---|---|---|
| Games per player | 2 | 4 | 8 |
| Games with a sponsor | 40% | 70% | 100% |
| Players who give | 0.2% | 0.5% | 1.6% |
| Sponsor income | $7 | $42 | $160 |
| Gifts after card fees | $4 | $23 | $74 |
| Hosting | $0.07 | $0.09 | $0.12 |
| Inference | $0 | $0 | $0 |
| **Net per month** | **$11** | **$65** | **$233** |

Games per player, sponsored share, gift size and hosting prices are our assumptions. A live test should measure them first. At the base rate, 10,000 monthly players would raise about $650 a month.

Costs stay under 1% of income because the game's model is a 34 KB file that runs in the player's browser. There is no inference server and no paid API. The photo reader loads only when a rescuer adds a photo. That first download is about 40 MB, or 0.6 cents at $0.15 per GB, and is not in the table.

**What is simulated:** the sponsor, its invoice and the $4.80 gift. No real payment is taken.

## Protection against abuse

Paying per game invites bots, so there are two limits.

- **Timing check.** A game counts for the sponsor only if the answer times look human. The player can always keep playing. In synthetic tests the check rejected every instant bot and every fixed-timer bot. It kept 99% or more of simulated people.
- **Daily cap.** The price rules stop a sponsor's bill at $30 a day, whatever the traffic.

A bot that copies human timing still passes our check. The demo has no server, so a live version must repeat the check there, apply the cap to all players together and limit each account to one paid game a day.

## Limits and next steps

- The listings are several years old. Refit on recent data and check the percentages again before launch.
- We have not shown that a sponsored bowl speeds up adoption. The money pays for care while a pet waits.
- We have no real players yet. The first test should be one sponsor, one month and two numbers: games per player and cost per counted game.

## Sources

1. M+R Benchmarks, as reported by iDonate: https://www.idonate.com/blog/how-is-your-donation-experience-stacking-up-to-benchmarks
2. Freerice FAQ: https://freerice.com/frequently-asked-questions
3. Stackmatix, Facebook ads CPM by country, 2026: https://stackmatix.com/blog/facebook-ads-cpm-by-country-2026
