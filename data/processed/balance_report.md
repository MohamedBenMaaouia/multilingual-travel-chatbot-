# Dataset balance report

Total rows: **3013**  (duplicates dropped: 0, bad spans dropped: 0)

## Rows per language and source

| lang | template (travel) | gpt travel | gpt non-travel | total |
|---|---|---|---|---|
| en | 720 | 552 | 227 | 1499 |
| fr | 717 | 563 | 234 | 1514 |

## Language x subcategory

| subcategory | en | fr | total |
|---|---|---|---|
| flight_search | 87 | 87 | 174 |
| flight_price | 87 | 87 | 174 |
| baggage | 83 | 82 | 165 |
| hotel_search | 87 | 87 | 174 |
| hotel_price | 87 | 87 | 174 |
| hotel_facilities | 78 | 77 | 155 |
| car_rental | 87 | 87 | 174 |
| transfer_taxi | 87 | 87 | 174 |
| public_transport | 87 | 87 | 174 |
| weather | 77 | 86 | 163 |
| activities | 87 | 87 | 174 |
| visa_documents | 87 | 87 | 174 |
| exchange_rate | 87 | 87 | 174 |
| trip_cost | 84 | 85 | 169 |
| payment_methods | 80 | 80 | 160 |
| non_travel | 227 | 234 | 461 |

## Split sizes

| split | en | fr | total | share |
|---|---|---|---|---|
| train | 1049 | 1058 | 2107 | 69.9% |
| val | 225 | 231 | 456 | 15.1% |
| test | 225 | 225 | 450 | 14.9% |

## Test rows per language x subcategory (smallest cells matter most)

| subcategory | en | fr |
|---|---|---|
| flight_search | 12 | 12 |
| flight_price | 13 | 14 |
| baggage | 12 | 12 |
| hotel_search | 14 | 13 |
| hotel_price | 13 | 13 |
| hotel_facilities | 12 | 11 |
| car_rental | 13 | 12 |
| transfer_taxi | 13 | 14 |
| public_transport | 13 | 12 |
| weather | 11 | 13 |
| activities | 12 | 14 |
| visa_documents | 13 | 14 |
| exchange_rate | 14 | 13 |
| trip_cost | 14 | 12 |
| payment_methods | 12 | 11 |
| non_travel | 34 | 35 |

## Entities

| lang | LOC | DATE | rows with ≥1 entity |
|---|---|---|---|
| en | 1251 | 288 | 1099 |
| fr | 1240 | 258 | 1078 |

## Leakage checks

- Templates appearing in more than one split: **0** (must be 0)
- Identical sentences appearing in more than one split: **0** (must be 0)
