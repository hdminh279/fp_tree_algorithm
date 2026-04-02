import math
from collections import Counter
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules  # ==== NEW ====
import pandas as pd
import random
from time import perf_counter  # ==== NEW ====


class FPNode:
    def __init__(self, item, parent):
        self.item = item
        self.count = 0
        self.parent = parent
        self.children = {}
        self.node_link = None

class FPTree:
    def __init__(self):
        self.root = FPNode(None, None)
        self.header = {} # item -> [support_count, first_node]

    def add_transaction(self, items, count=1):
        cur = self.root
        for it in items:
            if it in cur.children:
                cur.children[it].count += count
                cur = cur.children[it]
            else:
                node = FPNode(it, cur)
                node.count = count
                cur.children[it] = node
                # móc node-link vào header
                head = self.header[it][1]
                if head is None:
                    self.header[it][1] = node
                else:
                    while head.node_link:
                        head = head.node_link
                    head.node_link = node
                cur = node

def load_and_preprocess(path, min_items_per_basket=2, min_item_freq=None, sample_size=None, encoding = "utf-8", seed=42):
    with open(path, "r", encoding=encoding, errors="ignore") as f:
        lines = f.readlines()

    baskets = []
    for line in lines:
        # Tiền xử lý: tách, chuẩn hóa chữ thường, loại bỏ rỗng
        items = [it.strip().lower() for it in line.strip().split(",")]
        items = [it for it in items if it]
        # Loại bỏ phần tử trùng lặp trong cùng một giỏ
        items = list(set(items))
        # Lọc giỏ quá nhỏ
        if len(items) >= min_items_per_basket:
            baskets.append(items)
    # Lọc item hiếm xuất hiện dưới ngưỡng
    if min_item_freq is not None and min_item_freq > 1:
        freq = Counter(i for b in baskets for i in b)
        keep = {it for it, c in freq.items() if c >= min_item_freq}
        baskets = [[it for it in b if it in keep] for b in baskets]
        baskets = [b for b in baskets if len(b) >= min_items_per_basket]

    if sample_size is not None:
        random.seed(seed)
        if len(baskets) > sample_size:
            baskets = random.sample(baskets, k=sample_size)

    return baskets

def conditional_pattern_base(tree, item):
        cpb = []
        head = tree.header[item][1]
        node = head
        while node:
            cnt = node.count
            prefix = []
            parent = node.parent
            while parent and parent.item is not None:
                prefix.append(parent.item)
                parent = parent.parent
            prefix.reverse()
            if prefix:
                cpb.append((prefix, cnt))
            node = node.node_link
        return cpb

def build_conditional_tree(cpb, min_sup_count):
    # Đếm tần suất các item trong prefix paths
    counter = Counter()
    for prefix, cnt in cpb:
        for item in prefix:
            counter[item] += cnt
    
    filtered_items = {item: cnt for item, cnt in counter.items() if cnt >= min_sup_count}
    if not filtered_items:
        return None
    
    # Xây cây cpb-tree: Tạo cây mới và khởi tọa bảng header
    cond_tree = FPTree()
    for item, cnt in filtered_items.items():
        cond_tree.header[item] = [cnt, None]

    for prefix, cnt in cpb:
        valid_items = [item for item in prefix if item in filtered_items]
        valid_items.sort(key=lambda item: (-filtered_items[item], item))

        if valid_items:
            cond_tree.add_transaction(valid_items, count = cnt)
    
    return cond_tree

def mine_tree(tree, prefix, min_sup_count, target_len = None):
    patterns = []  # [(itemset, support)]
    
    # Lấy header theo thứ tự support tăng dần
    header_items = sorted(tree.header.items(), 
                         key=lambda x: (x[1][0], x[0]))
    
    for item, (support, head) in header_items:
        # Tạo new_itemset = prefix + item hiện tại
        new_itemset = prefix + [item]
        if target_len is None or len(new_itemset) == target_len:
            patterns.append((new_itemset, support))
        
        # Lấy CPB cho item này
        cpb = conditional_pattern_base(tree, item)
        if cpb:
            # Xây conditional tree
            cond_tree = build_conditional_tree(cpb, min_sup_count)
            if cond_tree:
                # Đệ quy với prefix mới
                suffix_patterns = mine_tree(cond_tree, 
                                         new_itemset, 
                                         min_sup_count,
                                         target_len)
                patterns.extend(suffix_patterns)
    
    return patterns

def fp_growth(transactions, min_sup = 0.5):
    min_sup_count = math.ceil(min_sup * len(transactions))  #Tính min_sup_count

    #Quét bảng dữ liệu lấy nhưng phần tử thỏa mãn
    counter = Counter()
    for t in transactions:
        counter.update(set(t))
    L1 = {item: cnt for item, cnt in counter.items() if cnt >= min_sup_count}
    print("===== Quét qua bảng dữ liệu lấy những phần tử thỏa mãn:  ===== \n", L1)

    #Sắp xếp lại
    L1_order = sorted(L1.items(), key = lambda kv:  (-kv[1], kv[0]))
    print("\n===== In lại các phần tử được sắp xếp theo thứ tự giảm dần =====\n", L1_order)
    order = [item for item, cnt in L1_order]
    pos = {item: i for i, item in enumerate(order)}
    print("\n===== Giao dịch sau khi được sắp xếp =====")
    ordered_tx = []
    for idx, t in enumerate(transactions, start=1):
        ft = [item for item in t if item in L1]
        ft.sort(key=lambda item: pos[item])
        if ft:
            ordered_tx.append(ft)
        print(f"T{idx} -> {ft}")

    #Xây cây FP_Tree
    tree = FPTree()
    for it, cnt in L1_order:          
        tree.header[it] = [cnt, None]
    header_sorted = sorted(tree.header.items(), key=lambda kv: (kv[1][0], kv[0]))

    #Thêm giao dịch vào cây
    for t in ordered_tx:
        tree.add_transaction(t)

    frequent_patterns = mine_tree(tree, [], min_sup_count)
    print("\n===== Frequent patterns (itemset: support) =====")
    for itemset, support in sorted(frequent_patterns, 
                                key=lambda x: (-x[1], len(x[0]))):  #sắp theo support giảm
        print(f"{itemset}: {support}")

    return frequent_patterns, tree, min_sup_count


if __name__ == "__main__":
    # ------------ THIẾT LẬP THAM SỐ ------------
    path = r"D:\DocsDrive\Docs\Data Mining\BTL\groceries.csv"
    transactions = load_and_preprocess(path, min_items_per_basket=2, sample_size=200, min_item_freq=2)
    print("Số giỏ hợp lệ sau tiền xử lý:", len(transactions))
    min_sup = 0.05
    min_conf = 0.10          # ==== NEW ====
    top_k_rules = 30         # ==== NEW ====

    # ------------ FP-GROWTH ------------
    print("============ THUẬT TOÁN FP-GROWTH ============")
    t0 = perf_counter()  # ==== NEW ====
    frequent_pattern, tree, min_sup_count = fp_growth(transactions, min_sup=min_sup)
    t1 = perf_counter()  # ==== NEW ====
    fp_time = t1 - t0    # ==== NEW ====

    # Chuyển frequent_pattern -> DataFrame theo format mlxtend (để sinh luật)  ==== NEW ====
    N = len(transactions)
    if frequent_pattern:
        df_fp = pd.DataFrame({
            "itemsets": [frozenset(sorted(items)) for items, cnt in frequent_pattern],
            "support_count": [cnt for items, cnt in frequent_pattern]
        })
        df_fp["support"] = df_fp["support_count"] / N
    else:
        df_fp = pd.DataFrame(columns=["itemsets", "support_count", "support"])

    # ------------ APRIORI ------------
    print("============ THUẬT TOÁN APIORI ============")
    te = TransactionEncoder()
    te_ary = te.fit(transactions).transform(transactions)
    df = pd.DataFrame(te_ary, columns = te.columns_)

    t2 = perf_counter()  
    frequent_itemsets = apriori(df, min_support=min_sup, use_colnames=True)
    t3 = perf_counter() 
    ap_time = t3 - t2    

    frequent_itemsets["support_count"] = (frequent_itemsets["support"] * len(transactions)).round().astype(int)
    frequent_itemsets = frequent_itemsets.sort_values(by=["support_count"], ascending=[False])
    pd.set_option("display.max_rows", None)
    pd.set_option("display.max_colwidth", None)
    print(frequent_itemsets)

    # ------------ SO KHỚP FP-GROWTH vs APRIORI ------------
    fp_map = {tuple(sorted(items)): cnt for items, cnt in frequent_pattern}
    ap_map = {tuple(sorted(s)): cnt
            for s, cnt in zip(frequent_itemsets["itemsets"], frequent_itemsets["support_count"])}

    print("\n== SO KHỚP FP-GROWTH vs APRIORI ==")
    print("Số tập FP:", len(fp_map), "| Số tập Apriori:", len(ap_map))
    print("Trùng hoàn toàn:", fp_map == ap_map)
    only_fp = [list(k) for k in (fp_map.keys() - ap_map.keys())]
    only_ap = [list(k) for k in (ap_map.keys() - fp_map.keys())]
    print("Chỉ có ở FP:", only_fp if only_fp else "(none)")
    print("Chỉ có ở Apriori:", only_ap if only_ap else "(none)")

    # ------------ BẢNG SO SÁNH HIỆU NĂNG (IN ĐẸP)  ------------  ==== NEW ====
    print("\n========================================")
    print("== SO SÁNH HIỆU NĂNG VÀ KẾT QUẢ ==")
    perf_df = pd.DataFrame({
        "Thuật toán": ["FP-Growth", "Apriori"],
        "Thời gian (s)": [round(fp_time, 4), round(ap_time, 4)],
        "Số tập mục tìm thấy": [len(fp_map), len(ap_map)]
    })
    print(perf_df.to_string(index=False))
    print("========================================\n")

    # ------------ SINH LUẬT KẾT HỢP TỪ HAI BÊN  ------------
    def rules_to_pretty(df_rules, top_k=10):
        if df_rules is None or df_rules.empty:
            return None
        out = df_rules.copy()
        out = out.sort_values(by=["lift", "confidence", "support"], ascending=[False, False, False])
        # format cột
        out["Antecedent"] = out["antecedents"].apply(lambda s: ", ".join(sorted(list(s))))
        out["Consequent"] = out["consequents"].apply(lambda s: ", ".join(sorted(list(s))))
        out["Support"]    = out["support"].round(4)
        out["Confidence"] = out["confidence"].round(4)
        out["Lift"]       = out["lift"].round(3)
        cols = ["Antecedent","Consequent","Support","Confidence","Lift"]
        return out[cols].head(top_k)

    #Luật từ APRIORI
    try:
        rules_ap = association_rules(frequent_itemsets, metric="confidence", min_threshold=min_conf)
    except Exception as e:
        rules_ap = pd.DataFrame()
    pretty_ap = rules_to_pretty(rules_ap, top_k=top_k_rules)

    #Luật từ FP-GROWTH
    try:
        rules_fp = association_rules(df_fp[["itemsets","support"]], metric="confidence", min_threshold=min_conf)
    except Exception as e:
        rules_fp = pd.DataFrame()
    pretty_fp = rules_to_pretty(rules_fp, top_k=top_k_rules)

    # In kết quả
    print("== SINH LUẬT KẾT HỢP (min_confidence =", min_conf, ") ==")
    if (pretty_ap is None or pretty_ap.empty) and (pretty_fp is None or pretty_fp.empty):
        print("Không tìm thấy luật nào thỏa mãn ngưỡng tin cậy.")
    else:
        # thống kê tổng
        n_ap = 0 if rules_ap is None else len(rules_ap)
        n_fp = 0 if rules_fp is None else len(rules_fp)
        print(f"Tổng số luật (Apriori): {n_ap}")
        print(f"Tổng số luật (FP-Growth): {n_fp}\n")

        if pretty_ap is not None and not pretty_ap.empty:
            print("** Top luật (Apriori) theo Lift **")
            print(pretty_ap.to_string(index=False))
            print()
        else:
            print("Apriori: Không có luật đạt ngưỡng.\n")

        if pretty_fp is not None and not pretty_fp.empty:
            print("** Top luật (FP-Growth) theo Lift **")
            print(pretty_fp.to_string(index=False))
            print()
        else:
            print("FP-Growth: Không có luật đạt ngưỡng.\n")
