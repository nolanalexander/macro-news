# Citations for macro_news.bib

Add these references to Zotero and export to `macro_news.bib`.

---

## Current Citations (Keep)

### News Sentiment & Text Analysis

1. **Tetlock (2007)** - "Giving Content to Investor Sentiment: The Role of Media in the Stock Market"
   - https://doi.org/10.1111/j.1540-6261.2007.01232.x
   - Journal of Finance
   - **Why cite**: Foundational paper establishing that media pessimism predicts stock price movements and trading volume. Directly supports the paper's core premise. ESSENTIAL - cannot be removed.

2. **Tetlock, Saar-Tsechansky & Macskassy (2008)** - "More Than Words: Quantifying Language to Measure Firms' Fundamentals"
   - https://doi.org/10.1111/j.1540-6261.2008.01362.x
   - Journal of Finance
   - **Why cite**: Shows negative words predict lower earnings at firm level. Supports the finding that specific categories (not aggregate) contain signal. ESSENTIAL.

### GDELT

3. **Leetaru & Schrodt (2013)** - "GDELT: Global Data on Events, Language, and Tone, 1979-2012"
   - https://www.gdeltproject.org/data/documentation/ISA.2013.GDELT.pdf
   - International Studies Association Annual Conference
   - **Why cite**: Introduces the GDELT database methodology. ESSENTIAL - must cite the data source.

4. **Cao et al. (2017)** - "Deep Learning Event-Driven Stock Prediction"
   - https://doi.org/10.1109/DSAA.2017.67
   - IEEE International Conference on Data Science and Advanced Analytics
   - **Why cite**: Prior work using GDELT for financial prediction. Shows this paper extends GDELT-finance literature to macro futures. KEEP.

### Event Studies

5. **Fama, Fisher, Jensen & Roll (1969)** - "The Adjustment of Stock Prices to New Information"
   - https://doi.org/10.2307/2525569
   - International Economic Review
   - **Why cite**: Origin of event study methodology. ESSENTIAL - any event study paper must cite this.

6. **Ball & Brown (1968)** - "An Empirical Evaluation of Accounting Income Numbers"
   - https://doi.org/10.1111/j.1475-679X.1968.tb00843.x
   - Journal of Accounting Research
   - **Why cite**: Pioneering event study on earnings. Supports discussion of calendar-based vs. continuous events. KEEP.

7. **Andersen, Bollerslev, Diebold & Vega (2003)** - "Micro Effects of Macro Announcements: Real-Time Price Discovery in Foreign Exchange"
   - https://doi.org/10.1257/000282803321455151
   - American Economic Review
   - **Why cite**: Shows macro news affects FX in real-time. Directly relevant to macro futures focus. ESSENTIAL.

8. **Gurkaynak, Sack & Swanson (2005)** - "Do Actions Speak Louder Than Words? The Response of Asset Prices to Monetary Policy Actions and Statements"
   - https://doi.org/10.1016/j.ijforecast.2004.10.001
   - International Journal of Central Banking
   - **Why cite**: Documents asset price responses to central bank communications. Directly supports finding that monetary policy themes perform well. ESSENTIAL given results.

### Return Prediction & Regularization

9. **Welch & Goyal (2008)** - "A Comprehensive Look at the Empirical Performance of Equity Premium Prediction"
   - https://doi.org/10.1093/rfs/hhm014
   - Review of Financial Studies
   - **Why cite**: Documents difficulty of OOS return prediction. Essential context for why panel regressions fail. ESSENTIAL.

10. **Tibshirani (1996)** - "Regression Shrinkage and Selection via the Lasso"
    - https://doi.org/10.1111/j.2517-6161.1996.tb02080.x
    - Journal of the Royal Statistical Society Series B
    - **Why cite**: Introduces LASSO methodology. Standard citation. ESSENTIAL.

11. **Zou & Hastie (2005)** - "Regularization and Variable Selection via the Elastic Net"
    - https://doi.org/10.1111/j.1467-9868.2005.00503.x
    - Journal of the Royal Statistical Society Series B
    - **Why cite**: Introduces elastic net methodology. Standard citation. ESSENTIAL.

### Alternative Data

12. **Kolanovic & Krishnamachari (2017)** - "Big Data and AI Strategies: Machine Learning and Alternative Data Approach to Investing"
    - J.P. Morgan Quantitative and Derivatives Strategy Report
    - **Why cite**: Comprehensive survey of alternative data in finance. Provides broader context. KEEP but could be removed if space constrained.

13. **Lopez de Prado (2018)** - "Advances in Financial Machine Learning"
    - https://doi.org/10.1002/9781119482086
    - Wiley (Book)
    - **Why cite**: Discusses ML challenges in finance including overfitting. Supports regression failure discussion. KEEP.

---

## Citations to Remove

14. **Engelberg, Reed & Ringgenberg (2012)** - "How are Shorts Informed? Short Sellers, News, and Information Processing"
    - https://doi.org/10.1016/j.jfineco.2011.05.002
    - Journal of Financial Economics
    - **REMOVE**: About short sellers' information processing, tangential to paper's focus. The claim it supports ("sentiment research extended to various contexts") is already covered by other citations.

15. **Hu et al. (2018)** - "Applying Deep Learning to Stock Market Prediction"
    - https://doi.org/10.1109/BigDataSE.2018.00118
    - IEEE International Conference on Big Data Science and Engineering
    - **REMOVE**: Redundant with Cao et al. (2017). Both cover GDELT + deep learning for stocks. Cao is from a more prominent venue.

---

## Citations to Add

### HIGH PRIORITY - Fill Critical Gaps

16. **De Bondt & Thaler (1985)** - "Does the Stock Market Overreact?"
    - https://doi.org/10.1111/j.1540-6261.1985.tb05004.x
    - Journal of Finance
    - **Why cite**: Paper says "behavioral finance literature, which suggests that markets may overreact" (line 39) but provides NO citation. This is the foundational paper on overreaction. MUST ADD.
    - **Where to cite**: Line 39 after "extreme news events"

17. **Barberis, Shleifer & Vishny (1998)** - "A Model of Investor Sentiment"
    - https://doi.org/10.1016/S0304-405X(98)00027-0
    - Journal of Financial Economics
    - **Why cite**: Theoretical model explaining both underreaction and overreaction. Reversion strategies (which perform well) are consistent with overreaction hypothesis. MUST ADD.
    - **Where to cite**: Line 39 with De Bondt & Thaler

18. **Jegadeesh & Titman (1993)** - "Returns to Buying Winners and Selling Losers: Implications for Stock Market Efficiency"
    - https://doi.org/10.1111/j.1540-6261.1993.tb04702.x
    - Journal of Finance
    - **Why cite**: Paper tests momentum strategies but doesn't cite the foundational momentum paper. This is the third most-cited paper in finance history. MUST ADD.
    - **Where to cite**: Line 126-127 where momentum strategy is defined, or in literature review

### MEDIUM PRIORITY - Strengthen Key Claims

19. **Caldara & Iacoviello (2022)** - "Measuring Geopolitical Risk"
    - https://doi.org/10.1257/aer.20191823
    - American Economic Review
    - **Why cite**: News-based geopolitical risk index affects asset prices. Directly validates finding that Unrest/Tensions themes perform well. Recent, high-impact paper from Fed economists.
    - **Where to cite**: Line 219 where geopolitical themes are discussed

20. **Moreira & Muir (2017)** - "Volatility-Managed Portfolios"
    - https://doi.org/10.1111/jofi.12513
    - Journal of Finance
    - **Why cite**: Paper uses inverse volatility weighting (lines 139-145) but doesn't cite volatility management literature. This paper shows volatility scaling improves Sharpe ratios.
    - **Where to cite**: Line 139 or methodology section

21. **Gu, Kelly & Xiu (2020)** - "Empirical Asset Pricing via Machine Learning"
    - https://doi.org/10.1093/rfs/hhz123
    - Review of Financial Studies
    - **Why cite**: Leading paper on ML for return prediction. Future research mentions deep learning (line 316). Would strengthen that discussion.
    - **Where to cite**: Line 316 in future research, or line 55 in lit review

### LOWER PRIORITY - Nice to Have

22. **Loughran & McDonald (2011)** - "When is a Liability not a Liability? Textual Analysis, Dictionaries, and 10-Ks"
    - https://doi.org/10.1111/j.1540-6261.2010.01625.x
    - Journal of Finance
    - **Why cite**: Seminal paper on financial text analysis showing domain-specific dictionaries outperform general ones. Conceptually relevant to theme-specific vs aggregate finding.
    - **Where to cite**: Literature review, to strengthen text analysis context
    - **Priority**: Lower - GDELT uses its own sentiment scoring, so less directly relevant

23. **Sharpe (1966)** - "Mutual Fund Performance"
    - https://doi.org/10.1086/294846
    - Journal of Business
    - **Why cite**: Introduces Sharpe ratio used throughout. Standard practice to cite methodology origins.
    - **Priority**: Low - many papers skip this for well-known metrics

---

## Summary

### Final Citation Count
- **Keep**: 13 current citations (remove 2)
- **Add**: 5-7 new citations
- **Total**: 16-18 citations

### Must-Add (Critical Gaps)
1. De Bondt & Thaler (1985) - behavioral overreaction claim has no citation
2. Barberis et al. (1998) - supports reversion strategy interpretation
3. Jegadeesh & Titman (1993) - momentum strategy needs foundational cite

### Should-Add (Strengthen Paper)
4. Caldara & Iacoviello (2022) - validates geopolitical findings
5. Moreira & Muir (2017) - supports volatility scaling methodology
6. Gu et al. (2020) - strengthens ML/future research discussion

### Optional (If Space Permits)
7. Loughran & McDonald (2011) - text analysis context
8. Sharpe (1966) - methodology origin

### Remove
- Engelberg et al. (2012) - tangential
- Hu et al. (2018) - redundant with Cao

---

## Text Changes Required

After adding citations, update the paper text:

**Line 39** (Introduction):
> "This framework draws on the behavioral finance literature, which suggests that markets may overreact or underreact to extreme news events."

Change to:
> "This framework draws on the behavioral finance literature, which suggests that markets may overreact \citep{debondtDoesStockMarket1985} or underreact \citep{barberisModelInvestorSentiment1998} to extreme news events."

**Line 126-127** (Methodology - Momentum):
> "\item \textbf{Momentum}: Take a position in the direction of the same-day return"

Consider adding after strategies list:
> "The momentum and reversion strategies draw on evidence that past returns predict future returns \citep{jegadeeshReturnsBuyingWinners1993, debondtDoesStockMarket1985}."

**Line 139** (Methodology - Vol scaling):
Consider adding:
> "...scaled by inverse volatility to target constant risk \citep{moreiraVolatilityManagedPortfolios2017}."

**Line 219** (Results - Geopolitical):
> "This pattern is consistent with the flight-to-quality behavior observed during geopolitical stress."

Consider adding:
> "This pattern is consistent with the flight-to-quality behavior observed during geopolitical stress \citep{caldaraMeasuringGeopoliticalRisk2022}."
