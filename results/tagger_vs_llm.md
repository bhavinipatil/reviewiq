# Tagger comparison on the gold set

Gold set: 300 sentences, 289 labelled (sentence, topic) pairs. Joint F1 has a bootstrap 95% interval; treat gaps smaller than the interval as noise.

| Tagger | Detect F1 | Joint F1 (95% CI) | Stance acc | Sentences/s |
|---|---|---|---|---|
| llm:hf:Qwen/Qwen2.5-7B-Instruct | 81.2% | 73.3% (69.1% to 78.2%) | 90.2% | 1.8 |
| hf:models/tagger_base | 78.6% | 73.2% (68.1% to 77.7%) | 93.1% | 395.4 |

## By slice (joint F1)

| Tagger | enriched | random |
|---|---|---|
| llm:hf:Qwen/Qwen2.5-7B-Instruct | 81.5% (n=150) | 60.4% (n=150) |
| hf:models/tagger_base | 77.7% (n=150) | 65.8% (n=150) |

`random` sentences are an unbiased sample. `enriched` sentences were picked because a topic word appears, which favours word-list methods on missed-topic errors.

## Per-topic joint F1 (topics with at least 5 gold labels)

| Topic | Support | llm:hf:Qwen/Qwen2.5-7B-Instruct | hf:models/tagger_base |
|---|---|---|---|
| cleaning | 21 | 78.4% | 74.4% |
| design | 11 | 84.6% | 69.6% |
| durability | 23 | 64.2% | 73.5% |
| fit_size | 44 | 81.7% | 81.8% |
| installation | 41 | 76.1% | 72.1% |
| noise | 6 | 76.9% | 0.0% |
| performance | 70 | 65.0% | 70.2% |
| price_value | 51 | 83.2% | 75.7% |
| shipping | 17 | 57.9% | 68.6% |

## Error analysis (first few mistakes per tagger)

### llm:hf:Qwen/Qwen2.5-7B-Instruct  (119 wrong sentences of 300)

- "These were a little difficult for me to get in, but that was due to the size of my stove and the space between the counter and stove."  gold={'installation': 'negative', 'fit_size': 'neutral'}  predicted={'installation': 'neutral', 'fit_size': 'neutral'}
- "No, you can't beat all the grounds free floating in all the water, or filtering through a material filter, but it is a nice way to brew concentrate."  gold={}  predicted={'performance': 'neutral'}
- "It's literally life changing for running the water out of hand knits after washing."  gold={'performance': 'positive'}  predicted={'cleaning': 'positive'}
- "Easy to buy from you and they fit great"  gold={'fit_size': 'positive'}  predicted={'fit_size': 'positive', 'shipping': 'positive'}
- "We've had the filter installed for a couple weeks and while I noticed a bit of an off taste the first couple glasses of water that quickly dissipated."  gold={}  predicted={'performance': 'neutral'}
- "I bought it last April so if you think of it as disposable its a good product."  gold={'durability': 'negative'}  predicted={'durability': 'neutral', 'price_value': 'positive'}
- "Has been installed for over 2 months and still working strong."  gold={'durability': 'positive'}  predicted={'durability': 'positive', 'performance': 'positive'}
- "<br /><br />UPDATE 8/18 and STILLL no response from anyone."  gold={}  predicted={'shipping': 'negative'}

### hf:models/tagger_base  (112 wrong sentences of 300)

- "These were a little difficult for me to get in, but that was due to the size of my stove and the space between the counter and stove."  gold={'installation': 'negative', 'fit_size': 'neutral'}  predicted={'fit_size': 'neutral'}
- "No, you can't beat all the grounds free floating in all the water, or filtering through a material filter, but it is a nice way to brew concentrate."  gold={}  predicted={'performance': 'positive'}
- ""  This stove protector looks good, fits, is nice, thin, easy to clean and really whoppingly expensive for a thin sheet of whatever the material is."  gold={'design': 'positive', 'fit_size': 'positive', 'cleaning': 'positive', 'price_value': 'negative'}  predicted={'price_value': 'positive', 'performance': 'positive'}
- "Easy to buy from you and they fit great"  gold={'fit_size': 'positive'}  predicted={'fit_size': 'positive', 'price_value': 'positive', 'installation': 'positive'}
- "We've had the filter installed for a couple weeks and while I noticed a bit of an off taste the first couple glasses of water that quickly dissipated."  gold={}  predicted={'installation': 'neutral'}
- "I had my dryer up and running within minutes of receiving this belt."  gold={'installation': 'positive'}  predicted={'installation': 'positive', 'performance': 'positive', 'shipping': 'positive'}
- "I bought it last April so if you think of it as disposable its a good product."  gold={'durability': 'negative'}  predicted={}
- "Has been installed for over 2 months and still working strong."  gold={'durability': 'positive'}  predicted={'durability': 'positive', 'performance': 'positive'}
