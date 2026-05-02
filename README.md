# Nordeus Job Fair 2026 - Data Science Challenge

**Autor:** Filip Milovanović

Predviđanje pobednika vikend turnira u igri Top Eleven.

## Struktura projekta

- `notebooks/` - celokupan tok projekta
- `data/` - skupovi podataka 
- `models/` - sačuvan model i scaler
- `submissions/` - finalne predikcije

##  Bonus Zadatka (Victory Assistant)

```bash
cd notebooks
pip install streamlit pandas joblib scikit-learn
streamlit run bonus.py
```


>Napomena: originalni dataset-ovi (`clan_matches_training.csv`, `clan_matches_test.csv`, `member_stats_training.csv`, `member_stats_test.csv`) nisu uključeni u repozitorijum.