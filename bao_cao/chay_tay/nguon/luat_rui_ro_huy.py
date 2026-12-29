"""Chạy tay Decision Tree (cây luật rủi ro hủy) trên 10 đơn thật của tập train, theo đúng src/train_decision_tree.py.
Chạy: python bao_cao/chay_tay/nguon/luat_rui_ro_huy.py"""
import numpy as np
import pandas as pd

from chung import TaiLieu, doc_bang, khop, mo_hinh_chot, nguyen, so, tex

from src.actions import action_for
from src.config import HIGH_RISK_PRECISION, LOW_RISK_CANCEL_RATE
from src.features import booking_X
from src.train_decision_tree import DecisionTree

HAT_GIONG, MOI_LOP, SAU, LA_MIN = 75, 5, 2, 2
COT = ["lead_time", "total_of_special_requests", "country_PRT", "market_segment_Online TA"]
KH = ["x_1", "x_2", "x_3", "x_4"]

# ---------------------------------------------------------------- dữ liệu
don = doc_bang("bookings")
train, val = don[don.split == "train"], don[don.split == "val"]
mau = pd.concat([train[train.is_canceled == c].sample(MOI_LOP, random_state=HAT_GIONG) for c in (0, 1)]).sort_index()
chot = mo_hinh_chot("luat_rui_ro_huy__decision_tree")
prep = chot.named_steps["prep"]
ten_cot = list(prep.get_feature_names_out())
vi_tri = [ten_cot.index(c) for c in COT]


def bien_doi(df):
    """Bước tiền xử lý của mô hình chốt (One-hot học trên toàn tập train), giữ lại 4 cột."""
    A = prep.transform(booking_X(df, True))
    return np.asarray(A.todense() if hasattr(A, "todense") else A, float)[:, vi_tri]


X, y = bien_doi(mau), mau.is_canceled.to_numpy()
N = len(y)


# ---------------------------------------------------------------- tính tay
def dem(ds):
    return [sum(1 for i in ds if y[i] == c) for c in (0, 1)]


def gini(d):
    return 1 - sum((v / sum(d)) ** 2 for v in d)


def cac_nguong(ds, j):
    """Bước 2 cho một thuộc tính: mọi ngưỡng hợp lệ và Gain của nó."""
    ds = sorted(ds, key=lambda i: X[i, j])
    kq = []
    for k in range(LA_MIN - 1, len(ds) - LA_MIN):              # mỗi nhánh có ít nhất LA_MIN đơn
        a, b = X[ds[k], j], X[ds[k + 1], j]
        if a == b:
            continue
        trai, phai = dem(ds[:k + 1]), dem(ds[k + 1:])
        g = gini(dem(ds)) - sum(trai) / len(ds) * gini(trai) - sum(phai) / len(ds) * gini(phai)
        kq.append({"j": j, "a": a, "b": b, "t": (a + b) / 2, "trai": trai, "phai": phai, "gain": g})
    return kq


nut = [{"ds": list(range(N)), "sau": 0}]
cho = [0]
while cho:                                                     # cùng thứ tự với src: nhánh trái xét trước
    k = cho.pop()
    n = nut[k]
    n["dem"], n["gini"] = dem(n["ds"]), gini(dem(n["ds"]))
    n["thu"], n["chon"] = [], None
    if n["gini"] <= 1e-12:
        n["dung"] = "Gini = 0, nút đã thuần khiết"
        continue
    if n["sau"] >= SAU:
        n["dung"] = f"đã ở độ sâu {SAU} = `max_depth`"
        continue
    assert len(n["ds"]) >= 2 * LA_MIN, "mẫu này không minh họa điều kiện dừng do quá ít đơn"
    for j in range(len(COT)):
        n["thu"] += cac_nguong(n["ds"], j)
    for u in n["thu"]:
        if u["gain"] > (n["chon"]["gain"] if n["chon"] else 0) + 1e-12:
            n["chon"] = u
    c = n["chon"]
    n["con"] = (len(nut), len(nut) + 1)
    nut += [{"ds": [i for i in n["ds"] if (X[i, c["j"]] <= c["t"]) == trai], "sau": n["sau"] + 1, "cha": k}
            for trai in (True, False)]
    cho += [n["con"][1], n["con"][0]]

# ---------------------------------------------------------------- đối chiếu với src
cay = DecisionTree(criterion="gini", max_depth=SAU, min_samples_split=2, min_samples_leaf=LA_MIN).fit(X, y)
print("Đối chiếu với src/train_decision_tree.py:")
khop("số nút", len(nut), cay.node_count_)
khop("số đơn từng lớp ở mỗi nút", [n["dem"] for n in nut], cay.value_)
khop("Gini mỗi nút", [n["gini"] for n in nut], cay.impurity_)
khop("cột chia", [n["chon"]["j"] if n["chon"] else -1 for n in nut], cay.feature_)
khop("ngưỡng chia", [n["chon"]["t"] if n["chon"] else np.nan for n in nut], cay.threshold_)
trong = [k for k, n in enumerate(nut) if n["chon"]]
la = [k for k, n in enumerate(nut) if not n["chon"]]
dong_gop = np.zeros(len(COT))
for k in trong:
    dong_gop[nut[k]["chon"]["j"]] += len(nut[k]["ds"]) / N * nut[k]["chon"]["gain"]
khop("độ quan trọng", dong_gop / dong_gop.sum(), cay.feature_importances_)


def di(x):
    k, duong = 0, []
    while nut[k]["chon"]:
        c = nut[k]["chon"]
        trai = x[c["j"]] <= c["t"]
        duong.append((k, c, trai))
        k = nut[k]["con"][0 if trai else 1]
    return k, duong


khop("lá của 10 đơn", [di(x)[0] for x in X], cay.apply(X))
moi = val[(val.lead_time > nut[0]["chon"]["t"])].sample(1, random_state=HAT_GIONG)
x_moi = bien_doi(moi)[0]
la_moi, duong_moi = di(x_moi)
khop("lá của đơn mới", la_moi, cay.apply(x_moi[None])[0])
khop("xác suất của đơn mới", np.array(nut[la_moi]["dem"]) / sum(nut[la_moi]["dem"]), cay.predict_proba(x_moi[None])[0])

# ---------------------------------------------------------------- viết
T = TaiLieu("Xây dựng luật rủi ro hủy với Decision Tree")
D = [f"D{i + 1}" for i in range(N)]


def ten(j):
    return f"`{COT[j]}`"


def nguong(j, t):
    return f"${KH[j]} \\le {tex(t, 1)}$"


def ds_don(ds):
    return ", ".join(D[i] for i in ds)


def ct_gini(ky, d):
    n = sum(d)
    return (rf"Gini({ky}) = 1 - \left(\frac{{{d[0]}}}{{{n}}}\right)^2 - \left(\frac{{{d[1]}}}{{{n}}}\right)^2 = {tex(gini(d))}")


def ct_gain(ky, n, u):
    m, a, b = len(n["ds"]), sum(u["trai"]), sum(u["phai"])
    return (rf"GG({ky};\ {KH[u['j']]} \le {tex(u['t'], 1)}) = {tex(n['gini'])} - \frac{{{a}}}{{{m}}} \times {tex(gini(u['trai']))}"
            rf" - \frac{{{b}}}{{{m}}} \times {tex(gini(u['phai']))} = {tex(u['gain'])}")


def bang_thu(k, ma):
    n = nut[k]
    dong = []
    for u in n["thu"]:
        d = "**" if u is n["chon"] else ""
        dong.append([ten(u["j"]), f"{d}{so(u['a'], 0)} và {so(u['b'], 0)}{d}", f"{d}{so(u['t'], 1)}{d}",
                     f"{u['trai'][0]} / {u['trai'][1]}", so(gini(u["trai"])), f"{u['phai'][0]} / {u['phai'][1]}",
                     so(gini(u["phai"])), f"{d}{so(u['gain'])}{d}"])
    T.bang(f"Mọi ngưỡng hợp lệ tại nút {k}", ma, ["Thuộc tính", "Hai giá trị liền kề", "Ngưỡng $t$", "Trái: 0 / 1",
           "Gini trái", "Phải: 0 / 1", "Gini phải", "$GG$"], dong, rong="4.6,2.2,1.6,1.5,1.4,1.5,1.4,1.6", can="lcrcrcrr")


T.muc("Mô tả dữ liệu đầu vào")
T.doan(f"""Cây luật dự đoán một đơn đặt phòng có bị hủy hay không (`is_canceled`: 1 là hủy, 0 là không hủy), rồi gắn cho mỗi lá
một hành động. Dữ liệu chạy tay là {N} đơn thật lấy từ tập train của bảng đã tiền xử lý `bookings_clean`, rút ngẫu nhiên
{MOI_LOP} đơn không hủy và {MOI_LOP} đơn hủy (`random_state = {HAT_GIONG}`). Hạt giống được chọn để {N} đơn đủ cho cây chia hết hai tầng.""")
T.doan("""Các đơn đi qua đúng phép biến đổi của mô hình đã chốt: cột số giữ nguyên, cột phân loại đổi sang One-hot Encoding.
Từ 96 đặc trưng sau biến đổi, bản chạy tay giữ bốn đặc trưng có độ quan trọng cao nhất trong mô hình đã chốt. Với One-hot Encoding:""")
T.ct(r"x_3 = \begin{cases} 1 & \text{nếu quốc gia là PRT} \\ 0 & \text{nếu khác} \end{cases} \qquad "
     r"x_4 = \begin{cases} 1 & \text{nếu phân khúc là Online TA} \\ 0 & \text{nếu khác} \end{cases}")
T.bang(f"{N} đơn train và bốn đặc trưng sau tiền xử lý", "ct-dt-du-lieu",
       ["Đơn", "Dòng trong bảng", "Quốc gia", "Phân khúc", "$x_1$ số ngày đặt trước", "$x_2$ số yêu cầu đặc biệt", "$x_3$ PRT",
        "$x_4$ Online TA", "$y$"],
       [[D[i], mau.index[i], mau.country.iloc[i], mau.market_segment.iloc[i], *(so(v, 0) for v in X[i]), y[i]] for i in range(N)],
       rong="1.1,1.7,1.7,2.6,1.9,2,1.2,1.6,0.9", can="lrllrrrrr")
T.bang("Tham số của mô hình đã chốt và của bản chạy tay", "ct-dt-tham-so", ["Tham số", "Mô hình đã chốt", "Chạy tay", "Ghi chú"], [
    ["`criterion`", "gini", "gini", "Giữ nguyên"],
    ["`class_weight`", "None", "None", "Mỗi đơn có trọng số 1"],
    ["`min_samples_split`", "2", "2", "Giữ nguyên"],
    ["`max_depth`", "6", str(SAU), f"Giảm vì chỉ có {N} đơn"],
    ["`min_samples_leaf`", "200", str(LA_MIN), f"Giảm vì chỉ có {N} đơn"]], rong="4,3.4,2.6,6")
T.doan("""Mọi phép tính dùng số chưa làm tròn, kết quả viết ra làm tròn 4 chữ số thập phân. Nếu nhân lại từ các số đã làm tròn, chữ số cuối có thể lệch 1 đơn vị.""")

T.muc("Bước 1: Tính độ hỗn loạn Gini của nút gốc")
T.doan("""Gini đo mức lẫn lộn của nhãn trong một nút $S$. Gọi $p_c$ là tỷ lệ đơn có nhãn $c$ trong $S$:""")
T.ct(r"Gini(S) = 1 - \sum_{c} p_c^2, \qquad p_c = \frac{\text{số đơn nhãn } c \text{ trong } S}{|S|}")
T.doan(f"""Nút chỉ có một loại nhãn thì Gini bằng 0; hai nhãn chia đôi thì Gini đạt lớn nhất là 0,5. Nút gốc (nút 0) chứa cả {N} đơn,
gồm {nut[0]['dem'][0]} đơn không hủy và {nut[0]['dem'][1]} đơn hủy:""")
T.ct(ct_gini("S_0", nut[0]["dem"]))

T.muc("Bước 2: Tính Gini Gain cho từng thuộc tính tại nút gốc")
T.doan("""Với mỗi thuộc tính $A$, thuật toán sắp các đơn theo giá trị tăng dần rồi thử chia đôi tại điểm giữa hai giá trị liền kề
khác nhau $a < b$. Đơn có $x_A \\le t$ sang nhánh trái, còn lại sang nhánh phải:""")
T.ct(r"t = \frac{a + b}{2}", r"GG(S, A) = Gini(S) - \frac{|S_\text{trái}|}{|S|}\,Gini(S_\text{trái}) - \frac{|S_\text{phải}|}{|S|}\,Gini(S_\text{phải})")
T.doan("""Hai tỷ số $|S_v|/|S|$ là trọng số theo kích thước nhánh, nên một nhánh rất thuần nhưng ít đơn không lấn át nhánh còn lại.
$GG$ càng lớn thì phép chia càng làm nhãn bớt lẫn lộn.""")
g0 = nut[0]["chon"]
xep = sorted(range(N), key=lambda i: X[i, g0["j"]])
T.doan(f"""Ví dụ với {ten(g0['j'])}. Thứ tự tăng dần là: {', '.join(f'{D[i]} ({so(X[i, g0["j"]], 0)})' for i in xep)}.
Vì `min_samples_leaf = {LA_MIN}`, hai điểm cắt ngoài cùng (chỉ để lại 1 đơn ở một nhánh) bị bỏ. Xét điểm cắt giữa {so(g0['a'], 0)} và {so(g0['b'], 0)}:""")
T.ct(rf"t = \frac{{{tex(g0['a'], 0)} + {tex(g0['b'], 0)}}}{{2}} = {tex(g0['t'], 1)}")
T.doan(f"""Nhánh trái có {sum(g0['trai'])} đơn ({g0['trai'][0]} không hủy, {g0['trai'][1]} hủy), nhánh phải có {sum(g0['phai'])} đơn
({g0['phai'][0]} không hủy, {g0['phai'][1]} hủy):""")
T.ct(ct_gini(r"S_\text{trái}", g0["trai"]), ct_gini(r"S_\text{phải}", g0["phai"]), ct_gain("S_0", nut[0], g0))
T.doan("""Làm tương tự cho mọi điểm cắt còn lại của cả bốn thuộc tính được @bang-ct-dt-nut0. Cột One-hot chỉ có hai giá trị 0 và 1
nên chỉ có một ngưỡng là 0,5.""")
bang_thu(0, "ct-dt-nut0")

T.muc("Bước 3: Chọn phép chia tốt nhất và lặp lại cho nút con")
c1, c2 = nut[0]["con"]
T.doan(f"""Gain lớn nhất ở nút gốc là {so(g0['gain'])}, thuộc về {ten(g0['j'])} với ngưỡng {so(g0['t'], 1)}. Nút gốc được chia thành:""")
T.y(f"Nút {c1} ({nguong(g0['j'], g0['t'])}): {ds_don(nut[c1]['ds'])}.",
    f"Nút {c2} (${KH[g0['j']]} > {tex(g0['t'], 1)}$): {ds_don(nut[c2]['ds'])}.")
for k in (c1, c2):
    n, c = nut[k], nut[k]["chon"]
    T.doan(f"""**Nút {k}** có {n['dem'][0]} đơn không hủy và {n['dem'][1]} đơn hủy. Lặp lại bước 1:""")
    T.ct(ct_gini(f"S_{k}", n["dem"]))
    T.doan(f"""Lặp lại bước 2 trên {len(n['ds'])} đơn của nút, được @bang-ct-dt-nut{k}. Thuộc tính không có trong bảng là thuộc tính không còn
ngưỡng nào để mỗi nhánh đủ {LA_MIN} đơn.""")
    bang_thu(k, f"ct-dt-nut{k}")
    bang_nhau = [u for u in n["thu"] if u is not c and abs(u["gain"] - c["gain"]) <= 1e-12]
    T.doan(f"""Gain lớn nhất thuộc về {ten(c['j'])} với ngưỡng {so(c['t'], 1)}{' (ứng viên cùng Gain đứng sau không thay thế ứng viên đứng trước)' if bang_nhau else ''}:""")
    T.ct(ct_gain(f"S_{k}", n, c))
    T.doan(f"""Nút {k} chia thành nút {n['con'][0]} ({ds_don(nut[n['con'][0]]['ds'])}) và nút {n['con'][1]} ({ds_don(nut[n['con'][1]]['ds'])}).""")
T.doan("""Bốn nút mới đều dừng và trở thành lá, theo các điều kiện dừng của mã nguồn: """
       + "; ".join(f"nút {k} vì {nut[k]['dung']}" for k in la) + ".")

T.muc("Kết quả trung gian: cây thu được")
dk = {0: "Gốc"}
for k in trong:
    c = nut[k]["chon"]
    dau = "" if k == 0 else dk[k] + "; "
    dk[nut[k]["con"][0]] = f"{dau}${KH[c['j']]} \\le {tex(c['t'], 1)}$"
    dk[nut[k]["con"][1]] = f"{dau}${KH[c['j']]} > {tex(c['t'], 1)}$"
T.bang("Các nút của cây chạy tay", "ct-dt-cay", ["Nút", "Điều kiện từ gốc", "Đơn", "Không hủy / hủy", "Gini", "$GG$ khi chia"],
       [[k, dk[k], ds_don(n["ds"]) if k else "Cả 10 đơn", f"{n['dem'][0]} / {n['dem'][1]}", so(n["gini"]),
         so(n["chon"]["gain"]) if n["chon"] else "Lá"] for k, n in enumerate(nut)], rong="1,5,4.4,2.2,1.5,1.9", can="cllcrr")
T.doan("""**Độ quan trọng của thuộc tính.** Mã nguồn cộng dồn Gain tại các nút dùng thuộc tính $j$, mỗi nút nhân với tỷ trọng số đơn của nút,
rồi chia cho tổng để các độ quan trọng cộng lại bằng 1:""")
T.ct(r"I_j = \sum_{S \text{ chia theo } j} \frac{|S|}{N}\,GG(S), \qquad \tilde{I}_j = \frac{I_j}{\sum_k I_k}")
T.ct(*(rf"I_{{{j + 1}}} = " + " + ".join(rf"\frac{{{len(nut[k]['ds'])}}}{{{N}}} \times {tex(nut[k]['chon']['gain'])}" for k in trong if nut[k]["chon"]["j"] == j)
       + rf" = {tex(dong_gop[j])}" for j in range(len(COT)) if dong_gop[j] > 0))
T.ct(r",\qquad ".join(rf"\tilde{{I}}_{{{j + 1}}} = \frac{{{tex(dong_gop[j])}}}{{{tex(dong_gop.sum())}}} = {tex(dong_gop[j] / dong_gop.sum())}"
                      for j in range(len(COT)) if dong_gop[j] > 0))
T.doan("Thuộc tính không được dùng để chia có độ quan trọng bằng 0.")

T.muc("Bước 4: Dự đoán tại lá và gắn hành động")
T.doan("""Xác suất của mỗi lớp tại lá là tỷ lệ đơn train của lớp đó trong lá, nhãn dự đoán là lớp có tỷ lệ lớn nhất:""")
T.ct(r"P(y = 1 \mid \text{lá}) = \frac{\text{số đơn hủy trong lá}}{\text{số đơn trong lá}}")
T.doan(f"""Sau khi dựng cây, mã nguồn so tỷ lệ hủy của lá với hai mốc: từ {so(HIGH_RISK_PRECISION * 100, 0)}% là mức Cao, không quá
{so(LOW_RISK_CANCEL_RATE * 100, 0)}% là mức Thấp, còn lại là Trung bình. Với lá mức Cao, hành động còn tùy tỷ lệ đơn đi theo nhóm và tỷ lệ đơn không đặt cọc trong lá.""")
hang, ket = [], {}
for k in la:
    g = mau.iloc[nut[k]["ds"]]
    tk = {"cancel_rate": nut[k]["dem"][1] / len(g), "share_no_deposit": float((g.deposit_type == "No Deposit").mean()),
          "share_group": float((g.customer_type.isin(["Group", "Transient-Party"]) | g.market_segment.eq("Groups")).mean())}
    muc = "Cao" if tk["cancel_rate"] >= HIGH_RISK_PRECISION else "Thấp" if tk["cancel_rate"] <= LOW_RISK_CANCEL_RATE else "Trung bình"
    ket[k] = (tk, muc, action_for(tk), int(nut[k]["dem"][1] > nut[k]["dem"][0]))
    hang.append([k, rf"$\frac{{{nut[k]['dem'][1]}}}{{{len(g)}}} = {tex(tk['cancel_rate'])}$", ket[k][3], so(tk["share_group"], 2),
                 so(tk["share_no_deposit"], 2), muc, ket[k][2]])
khop("nhãn tại lá", [ket[k][3] for k in la], cay.leaf_proba()[la].argmax(axis=1))
T.bang("Tỷ lệ hủy, mức rủi ro và hành động của bốn lá", "ct-dt-la", ["Lá", "Tỷ lệ hủy", "Nhãn", "Tỷ lệ đi theo nhóm", "Tỷ lệ không cọc", "Rủi ro", "Hành động"],
       hang, rong="0.9,2.7,1.2,1.9,1.9,2,5.4", can="ccccccl")
if any(nut[k]["dem"][0] == nut[k]["dem"][1] for k in la):
    T.doan("Khi hai lớp bằng nhau, hàm `argmax` lấy lớp đứng trước, nên nhãn là 0.")

T.muc("Giải thích cách mô hình tạo ra kết quả đầu ra")
r = moi.iloc[0]
T.doan(f"""Lấy một đơn chưa dùng để dựng cây, dòng {moi.index[0]} của tập validation: `lead_time` = {so(r.lead_time, 0)}, số yêu cầu đặc biệt = {so(r.total_of_special_requests, 0)},
`country` = {r.country}, `market_segment` = {r.market_segment}. Sau tiền xử lý, $x = [{';\\; '.join(tex(v, 0) for v in x_moi)}]$. Đơn đi từ gốc:""")
T.y(*(f"Nút {k}: ${KH[c['j']]} = {tex(x_moi[c['j']], 0)} {'\\le' if trai else '>'} {tex(c['t'], 1)}$ nên sang nhánh {'trái' if trai else 'phải'}, tới nút {nut[k]['con'][0 if trai else 1]}."
      for k, c, trai in duong_moi))
tk, muc, viec, nhan = ket[la_moi]
T.doan(f"""Lá {la_moi} có {nut[la_moi]['dem'][1]} trong {sum(nut[la_moi]['dem'])} đơn train bị hủy, nên xác suất hủy là {so(tk['cancel_rate'])}, nhãn dự đoán là {nhan}
({'hủy' if nhan else 'không hủy'}), mức rủi ro {muc} và hành động đề xuất là “{viec}”. Nhãn thật của đơn này là {r.is_canceled} ({'hủy' if r.is_canceled else 'không hủy'}).
{'Cây dự đoán đúng.' if nhan == r.is_canceled else f'Cây dự đoán sai: cây học từ {N} đơn chỉ để minh họa cách tính, không dùng để đánh giá mô hình.'}""")
T.doan(f"""Mỗi đường đi từ gốc đến lá đọc được thành một luật, ví dụ với lá {la_moi}: nếu {dk[la_moi].replace('; ', ' và ')} thì tỷ lệ hủy là {so(tk['cancel_rate'] * 100, 0)}%.
Đây là lý do dự án dùng Decision Tree cho bài toán này. Cây đã chốt được dựng bằng đúng các bước trên, chỉ khác là học từ {nguyen(len(train))} đơn train và 96 đặc trưng.""")
T.doan("""Khi chạy mã nguồn huấn luyện của dự án (`train_decision_tree.py`) trên cùng dữ liệu và tham số, số đơn, Gini, cột chia, ngưỡng, độ quan trọng
và lá của từng đơn đều trùng với kết quả tính tay.""")
T.ghi("luat_rui_ro_huy")
