# rule_miner.py

import pandas as pd
import numpy as np
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

def load_rules(csv_path='walmart-products.csv', min_support=0.02, lift_thresh=1):
    df = pd.read_csv(csv_path)

    # Clean relevant columns
    df = df.dropna(subset=['product_id', 'product_name', 'category_name', 'final_price', 'rating'])
    df = df[(df['product_name'].str.len() > 3) & (df['category_name'].str.len() > 3)]

    # Simulate session IDs to create transactions
    df['session_id'] = np.random.randint(0, 100, size=len(df))

    # Group by session to create transaction lists of categories
    transactions = df.groupby('session_id')['category_name'].apply(lambda x: list(set(x))).reset_index()

    # One-hot encode the transaction list
    te = TransactionEncoder()
    te_ary = te.fit(transactions['category_name']).transform(transactions['category_name'])
    df_encoded = pd.DataFrame(te_ary, columns=te.columns_)

    # Mine frequent itemsets
    itemsets = apriori(df_encoded, min_support=min_support, use_colnames=True)

    # Generate association rules
    rules = association_rules(itemsets, metric="lift", min_threshold=lift_thresh)

    # Convert frozensets to readable strings
    rules['antecedents'] = rules['antecedents'].apply(lambda x: ', '.join(list(x)))
    rules['consequents'] = rules['consequents'].apply(lambda x: ', '.join(list(x)))

    return rules.sort_values(by='confidence', ascending=False)
