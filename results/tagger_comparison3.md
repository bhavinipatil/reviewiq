# Tagger comparison on the gold set

Gold set: 300 sentences, 289 labelled (sentence, topic) pairs. Joint F1 has a bootstrap 95% interval; treat gaps smaller than the interval as noise.

| Tagger | Detect F1 | Joint F1 (95% CI) | Stance acc | Sentences/s |
|---|---|---|---|---|
| rules | 69.1% | 48.5% (42.8% to 54.3%) | 70.2% | 25540.6 |
| hf:models/tagger_deberta | 73.8% | 64.8% (60.1% to 69.3%) | 87.9% | 349.5 |
| hf:models/tagger_deberta2 | 77.8% | 68.3% (63.8% to 72.7%) | 87.7% | 1366.1 |

## By slice (joint F1)

| Tagger | enriched | random |
|---|---|---|
| rules | 52.4% (n=150) | 40.0% (n=150) |
| hf:models/tagger_deberta | 71.2% (n=150) | 55.4% (n=150) |
| hf:models/tagger_deberta2 | 73.4% (n=150) | 60.4% (n=150) |

`random` sentences are an unbiased sample. `enriched` sentences were picked because a topic word appears, which favours word-list methods on missed-topic errors.

## Per-topic joint F1 (topics with at least 5 gold labels)

| Topic | Support | rules | hf:models/tagger_deberta | hf:models/tagger_deberta2 |
|---|---|---|---|---|
| cleaning | 21 | 53.3% | 69.2% | 72.7% |
| design | 11 | 44.4% | 43.7% | 52.2% |
| durability | 23 | 60.0% | 51.6% | 56.1% |
| fit_size | 44 | 71.4% | 75.7% | 82.5% |
| installation | 41 | 60.2% | 68.8% | 75.0% |
| noise | 6 | 100.0% | 25.0% | 25.0% |
| performance | 70 | 0.0% | 60.6% | 66.2% |
| price_value | 51 | 46.9% | 76.5% | 66.7% |
| shipping | 17 | 30.3% | 60.0% | 59.5% |

## Error analysis (first few mistakes per tagger)

### rules  (173 wrong sentences of 300)

- "These were a little difficult for me to get in, but that was due to the size of my stove and the space between the counter and stove."  gold={'installation': 'negative', 'fit_size': 'neutral'}  predicted={'fit_size': 'neutral'}
- "Using this saves money over buying expensive pods and you can adjust the amont of grounds to your taste."  gold={'price_value': 'positive'}  predicted={'price_value': 'negative'}
- "Our water taste great wth this filter."  gold={'performance': 'positive'}  predicted={}
- "It's literally life changing for running the water out of hand knits after washing."  gold={'performance': 'positive'}  predicted={'cleaning': 'neutral'}
- "Don't waste money on this."  gold={'price_value': 'negative'}  predicted={'price_value': 'positive'}
- "Doesn’t fit my dishwasher, but I broke off some of the bottom to make it fit"  gold={'fit_size': 'negative'}  predicted={'fit_size': 'negative', 'cleaning': 'negative', 'durability': 'negative'}
- ""  This stove protector looks good, fits, is nice, thin, easy to clean and really whoppingly expensive for a thin sheet of whatever the material is."  gold={'design': 'positive', 'fit_size': 'positive', 'cleaning': 'positive', 'price_value': 'negative'}  predicted={'design': 'positive', 'fit_size': 'positive', 'cleaning': 'positive', 'price_value': 'positive'}
- "We've had the filter installed for a couple weeks and while I noticed a bit of an off taste the first couple glasses of water that quickly dissipated."  gold={}  predicted={'installation': 'neutral'}

### hf:models/tagger_deberta  (153 wrong sentences of 300)

- "These were a little difficult for me to get in, but that was due to the size of my stove and the space between the counter and stove."  gold={'installation': 'negative', 'fit_size': 'neutral'}  predicted={'fit_size': 'negative'}
- "No, you can't beat all the grounds free floating in all the water, or filtering through a material filter, but it is a nice way to brew concentrate."  gold={}  predicted={'performance': 'positive'}
- "These are easy to clean and a great value."  gold={'cleaning': 'positive', 'price_value': 'positive'}  predicted={'price_value': 'positive', 'performance': 'positive', 'cleaning': 'positive'}
- "It's literally life changing for running the water out of hand knits after washing."  gold={'performance': 'positive'}  predicted={'performance': 'positive', 'cleaning': 'positive'}
- ""  This stove protector looks good, fits, is nice, thin, easy to clean and really whoppingly expensive for a thin sheet of whatever the material is."  gold={'design': 'positive', 'fit_size': 'positive', 'cleaning': 'positive', 'price_value': 'negative'}  predicted={'fit_size': 'positive', 'durability': 'positive', 'price_value': 'positive', 'design': 'positive'}
- "Easy to buy from you and they fit great"  gold={'fit_size': 'positive'}  predicted={'fit_size': 'positive', 'installation': 'positive'}
- "We've had the filter installed for a couple weeks and while I noticed a bit of an off taste the first couple glasses of water that quickly dissipated."  gold={}  predicted={'performance': 'positive'}
- "Great little part."  gold={}  predicted={'design': 'positive'}

### hf:models/tagger_deberta2  (136 wrong sentences of 300)

- "These were a little difficult for me to get in, but that was due to the size of my stove and the space between the counter and stove."  gold={'installation': 'negative', 'fit_size': 'neutral'}  predicted={'fit_size': 'neutral'}
- "No, you can't beat all the grounds free floating in all the water, or filtering through a material filter, but it is a nice way to brew concentrate."  gold={}  predicted={'performance': 'positive'}
- "Using this saves money over buying expensive pods and you can adjust the amont of grounds to your taste."  gold={'price_value': 'positive'}  predicted={'price_value': 'positive', 'performance': 'positive'}
- "It's literally life changing for running the water out of hand knits after washing."  gold={'performance': 'positive'}  predicted={'performance': 'positive', 'cleaning': 'positive'}
- ""  This stove protector looks good, fits, is nice, thin, easy to clean and really whoppingly expensive for a thin sheet of whatever the material is."  gold={'design': 'positive', 'fit_size': 'positive', 'cleaning': 'positive', 'price_value': 'negative'}  predicted={'fit_size': 'positive', 'durability': 'positive', 'price_value': 'positive', 'design': 'positive', 'cleaning': 'positive'}
- "Easy to buy from you and they fit great"  gold={'fit_size': 'positive'}  predicted={'fit_size': 'positive', 'installation': 'positive'}
- "We've had the filter installed for a couple weeks and while I noticed a bit of an off taste the first couple glasses of water that quickly dissipated."  gold={}  predicted={'performance': 'positive'}
- "I had my dryer up and running within minutes of receiving this belt."  gold={'installation': 'positive'}  predicted={'installation': 'positive', 'performance': 'positive', 'shipping': 'positive'}
