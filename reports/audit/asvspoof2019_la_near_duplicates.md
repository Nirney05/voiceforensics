# Near-duplicate trial: ASVspoof 2019 LA

Scope: the 3,000-clip pilot sample of the official train and dev partitions. The test partition was not searched.

| pair type | pairs | median BER | median spectral correlation (15 closest) | random same-attack pairs |
|---|---|---|---|---|
| A06 and A06 | 94 | 0.079 | 0.996 | 0.618 |
| genuine and A06 | 30 | 0.123 | 0.985 | 0.705 |
| A02 and A02 | 5,589 | 0.331 | 0.813 | 0.610 |

BER is the fingerprint bit error rate; the search reports pairs below 0.35.

- **A06 matches look real.** A06 is voice conversion by spectral filtering, and these clips appear to be the same source
  recording converted to different speakers, or the genuine source itself.
- **They cross partitions.** 68 of the 121 pairs below BER 0.15 join a train clip and a dev clip. At BER below 0.25,
  69 of 1,484 sampled dev clips have a close match in the sampled training clips. The full partitions probably have more.
- **Most A02 matches look like shared vocoder character, not copies.** The 0.35 threshold has not been calibrated on
  hand-labelled speech pairs and is too loose for this attack.

Consequence: speakers and exact audio do not overlap, but some source recordings do, so dev EER is likely optimistic.
The official partitions are kept unchanged so results stay comparable with published work. Whether test clips share
source recordings with training clips is unknown.
