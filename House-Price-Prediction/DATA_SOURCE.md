# Data source and attribution

**Dataset:** House Sales in King County, Washington, USA (including Seattle).
**Period:** May 2014 through May 2015.
**Original publication:** https://www.kaggle.com/datasets/harlfoxem/housesalesprediction
**CSV mirror used (retrieved 31 December 2026):** https://github.com/jmatth11/King-County-House-Data-Set/blob/master/kc_house_data.csv
**License:** CC0 / Public Domain, as documented by the CRAN moderndive package data reference:
https://search.r-project.org/CRAN/refmans/moderndive/html/house_prices.html
https://rdrr.io/cran/moderndive/man/house_prices.html

The source file contains 21,613 house sales and 21 columns. The bundled CSV retains every source row and 14 relevant columns (property ID, sale date, sale price, and 11 input features). The script performs cleaning and grouping after import. The original Kaggle dataset is used only as data, not as a tutorial or borrowed implementation.

The sale price is in US dollars. The dataset is historical and does not represent current home values. The property ID is used solely to group repeated sales; it is not an input to the prediction model.
