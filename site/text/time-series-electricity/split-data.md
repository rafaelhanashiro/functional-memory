The [Monash dataset](https://zenodo.org/records/4656140) records hourly electricity demand for **321 customers** from 2012 through 2014. Each customer has 26,304 readings. We write $X_{c,t}$ for customer $c$’s demand at hour $t$.

The three customer groups are disjoint. Training windows can start at the first reading. The last column counts the hours used to compute each customer’s variance.

| Customer group | Period | Hours used |
| --- | --- | ---: |
| Training (241) | 1 Jan 2012 – 1 Oct 2013 | 15,360 |
| Validation (40) | 2 Oct – 31 Dec 2013 | 2,112 |
| Unseen test (40) | 2014 | 8,640 |

We make **22 forecasts per validation customer** and **90 per test customer**. Each covers 96 hours. We advance by 97 hours so the targets are disjoint and the start hour shifts by one. The [test score](#training) uses $90 \times 96 = 8{,}640$ of the 8,760 hours in 2014. Both the error and the variance exclude the gaps and unused hours at the end of the year.
