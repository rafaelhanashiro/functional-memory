The [dataset](https://zenodo.org/records/4656140) records hourly demand for **321 customers** from 2012 through 2014, with **26,304 readings** each. $X_{c,t}$ denotes demand for customer $c$ at hour $t$.

The training, validation and test groups have no customers in common. For each training customer, we reserve the **first 28 days (672 hours) for calibration**. We use that customer's RMS demand over these days to scale their [training loss](#training).

| Use | Customers | Period |
| --- | ---: | --- |
| Calibration | 241 | 1 Jan – 28 Jan 2012 |
| Training windows | 241 | 29 Jan 2012 – 1 Oct 2013 |
| Validation targets | 40 | 2 Oct – 31 Dec 2013 |
| Test targets | 40 | 2014 |
