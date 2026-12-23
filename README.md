# touchicl-lab

Mô hình đồ chơi exact (mọi số là `Fraction`, thư viện chuẩn thuần) về
ba thành phần của **tactile in-context learning**: cắt demonstration
quanh chuyển đổi tiếp xúc (CCC), độ hạt hành động thích ứng theo
trạng thái tiếp xúc (ARG), và giám sát xúc giác tần số cao ngắt bất
thường giữa chunk kèm thư viện kỹ năng tự tiến hoá. Câu hỏi của lab:
mỗi thành phần thật sự mua được gì, và nó sụp ở điều kiện nào?

Lấy cảm hứng từ abstract của *TouchICL: Efficient and Evolving
Tactile In-Context Learning for Contact-Rich Robot Manipulation*
(arXiv:2612.37035, nộp 22/12/2026). Lab này **không tái lập**
TouchICL hay benchmark của tác giả (UniVTAC/OpenViTac/TacMind;
abstract không công bố số liệu định lượng, chỉ khẳng định vượt
baseline tactile ICL về thành công, hiệu quả suy luận và độ tin cậy
vật lý). Mọi mô hình dưới đây do lab tự định nghĩa tường minh để đếm
được toàn bộ.

## Mô hình

- **Trace lực** độ dài `T` trên mức {0, 1, 2}, Markov ở yên với xác
  suất `stay` (trace tiếp xúc hằng từng đoạn); cảm biến đọc sai với
  xác suất `noise`. Policy context giữ một tập token quan sát, khôi
  phục bằng giữ giá trị token cuối: `full` giữ tất cả, `ccc` giữ
  neo + mọi chuyển đổi quan sát, `median` lọc median-3 rồi giữ
  chuyển đổi, `stride2` giữ mỗi bước thứ hai.
- **CCC có trần ngân sách** `B` token đoạn: giữ `B` đoạn đầu / `B`
  đoạn dài nhất / `B` đoạn tối ưu (census toàn bộ trace) / lấy mẫu
  đều `B` token, không nhiễu cảm biến.
- **Pha loãng attention**: `k` token khóa tranh với `m` token nhiễu
  trọng số tương đối `w`; xác suất attention rơi vào token khóa là
  `k/(k+w·m)`.
- **Thực thi**: episode 16 bước, bất thường khởi phát mỗi bước với
  xác suất `q`; VLM được gọi ở biên chunk; monitor cục bộ kiểm tra
  mỗi bước, phát hiện bất thường với xác suất `s`/bước, báo động
  giả `f`/bước; ngắt tốn một lần gọi VLM và khôi phục thành công
  với xác suất `r`; bất thường không bị phát hiện quá `L = 2` bước
  là hỏng, còn sống tới biên chunk thì lần replan nhận ra.
- **Thư viện kỹ năng**: `M` loại bất thường rút đều mỗi episode;
  loại đã có trong thư viện khôi phục với `r_lib = 95%`, loại lạ
  thăm dò thành công `r_probe = 50%` rồi được ghi vào thư viện —
  đúng với xác suất `1−eps`, nhiễm độc với xác suất `eps` (sau đó
  chỉ khôi phục 10%). Biến thể novelty: mỗi episode loại hoàn toàn
  mới với xác suất `nu`.

## Phát hiện chính

1. **CCC không mất thông tin so với bản quan sát — nó chỉ rẻ khi
   trace thật sự hằng từng đoạn, và nhiễu cảm biến ăn hết khoản
   tiết kiệm.** Giữ mọi chuyển đổi quan sát khôi phục đúng trace
   quan sát, nên sai số CCC bằng sai số `full` ở mọi cấu hình
   (đồng nhất thức, có test). Token CCC không nhiễu là
   `1 + (T−1)(1−stay)`: `stay = 0,9` chỉ 2,10 token/12, nhưng
   `stay = 0,5` đã 6,50 — hơn cả `stride2` (6 token). Nhiễu làm
   phình token vì mỗi lần đọc sai tạo chuyển đổi giả: `stay = 0,9`,
   nhiễu 0 → 20% token đi 2,10 → 5,28 (×2,5), khoản tiết kiệm so
   với `full` co từ 82,5% còn 56,0%. Lọc median-3 trước khi cắt
   giữ token ở 2,92 tại nhiễu 20% và sai số còn thấp hơn cả `full`
   (2,099 so 3,200) vì nó khử nhiễu — nhưng khi không nhiễu nó tự
   gây sai số 0,100 ở `stay = 0,9` và 2,500 ở `stay = 0,5` (xoá
   đoạn ngắn thật). Cắt quanh chuyển đổi là nén không mất mát của
   *quan sát*, không phải của *sự thật*.
2. **Trần ngân sách biến CCC thành bài toán chọn đoạn, và chọn
   đoạn dài nhất gần tối ưu còn giữ đoạn đầu thì không.** Census
   `T = 9, stay = 0,75, B = 3`: sai số giữ-đầu 1,059, giữ-dài-nhất
   0,710, tối ưu 0,534, lấy mẫu đều 2,625 — đều tệ hơn giữ-đầu
   2,5 lần ở cùng ngân sách. Nhưng xác suất số đoạn vừa trần chỉ
   67,85% ở cấu hình này và 14,45% ở `stay = 0,5, B = 3`: ngân
   sách token cố định là một cược vào độ hằng của trace, và khi
   cược thua, thứ tự ưu tiên đoạn quyết định thiệt hại.
3. **Cắt token nhiễu mua attention theo tỉ lệ, không theo số
   tuyệt đối.** `k = 4` token khóa giữa `m = 116` token nhiễu
   trọng số `w = 1/4`: xác suất attention trúng khóa 12,12%; cắt
   nhiễu 4 lần lên 35,56%, cắt 16 lần lên 69,57%. Cùng tỉ lệ cắt
   cho cùng hệ số nhân bất kể quy mô — "cắt overhead" chỉ có nghĩa
   kèm trọng số tương đối của token nhiễu, thứ abstract không đo.
4. **Monitor tốt làm độ hạt chunk gần như miễn phí; báo động giả
   mới là chi phí thật.** `q = 5%`, monitor `s = 90%, f = 2%`:
   thành công 89,60% ở `h = 1` (16,24 lần gọi) và 89,55% ở
   `h = 16` (2,04 lần gọi) — chunk dài gấp 16 tốn 0,05 điểm.
   Không monitor, `h = 16` sụp còn 50,83% so 93,15% ở `h = 2`.
   Nhưng nâng `f` lên 10% kéo mọi `h` xuống ~79,3% và `f = 20%`
   (dù `s = 100%`) xuống 67,79%: mỗi báo động giả là một lần rút
   rủi ro khôi phục `1−r`. Độ nhạy phát hiện mua tự do chọn chunk;
   tỉ lệ báo động giả quyết định giá.
5. **ARG thích ứng theo pha mua lần gọi bằng một ít thành công —
   và chỉ đáng khi có monitor.** Hai pha (8 bước tự do `q = 1%` +
   8 bước tiếp xúc `q = 10%`), monitor `s = 50%, f = 2%`: cố định
   `h = 2` đạt 89,63%/8,65 lần gọi; thích ứng (tự do `h = 8`, tiếp
   xúc `h = 2`) đạt 89,12%/5,67 lần gọi — mất 0,51 điểm, tiết
   kiệm 34% lần gọi. Không monitor, cùng thích ứng mất 4,13 điểm
   (88,97% so 93,10%) vì bất thường trong chunk dài pha tự do
   vẫn chết quá dung sai `L = 2` dù hiếm. Granularity thích ứng
   không tự đứng được; nó vay độ an toàn của monitor.
6. **So với baseline thành công nhất, monitor + chunk dài không
   bao giờ thắng thành công — nó thắng chi phí, và báo động giả
   xoá cả hai.** Census `q × f`: `h = 8` + monitor `s = 90%` so
   `h = 2` không monitor, tại `f = 0` thua 0,11–2,14 điểm thành
   công nhưng chỉ tốn 0,27–0,45× lần gọi; tại `f = 5%` thua
   ~7,6–8,1 điểm ở mọi `q`, tại `f = 10%` thua ~13,6–14,6 điểm.
   Báo cáo "ít lần gọi VLM hơn, thành công cao hơn" hàm ý baseline
   không phải chunk ngắn tối ưu-thành-công, hoặc `f` gần 0 — hai
   điều kiện cần nêu rõ.
7. **Thư viện kỹ năng tự tiến hoá chỉ đáng khi loại bất thường
   lặp lại và ghi chép sạch.** `N = 20` episode, không thư viện
   50,00%: `M = 2` loại đạt 86,03%, `M = 8` đạt 68,90%, `M = 64`
   chỉ 53,19%. Nhiễm độc `eps = 25%` kéo `M = 8` xuống 59,98%,
   `eps = 50%` gần như xoá sạch lợi ích ở mọi `M` (50,18–52,00%).
   Novelty `nu = 50%` kéo `M = 8, N = 20` từ 68,90% xuống 55,58%;
   `nu = 100%` đúng bằng thăm dò thuần 50,00% ở mọi `N`. Lợi ích
   thư viện là hàm của phân phối lặp lại của thế giới, không phải
   của cơ chế ghi nhớ.

## Chạy

```bash
python3 -m unittest discover -s tests   # 24 test
python3 -m benchmarks.bench             # 8 bảng exact
```

## English summary

Exact toy models (all `Fraction`, standard library only) of the
three TouchICL components (arXiv:2612.37035, abstract only; no
author numbers reproduced). Contact-aware context construction is
lossless with respect to the *observed* trace -- its error equals
keeping everything, identically -- but its token count
1 + (T-1)(1-stay) only beats uniform stride sampling when the
force trace is genuinely piecewise constant, and sensor noise
inflates it 2.5x (2.10 to 5.28 of 12 tokens at stay=0.9, noise
0 to 20%) through spurious transitions; a median-3 pre-filter
caps tokens and even beats full-context error under noise, at the
price of erasing short true segments when there is none. Under a
hard token budget, keeping the longest segments is near-optimal
(0.710 vs 0.534 optimal error) while uniform sampling is 2.5x
worse than keeping the first segments, and the budget only fits
67.85% of traces at stay=0.75, B=3. Attention mass on key tokens
scales with the distractor cut ratio, not absolute counts. A
reactive monitor with 90% per-step detection makes chunk size
nearly free (89.60% success at h=1 with 16.24 VLM calls vs
89.55% at h=16 with 2.04), but false alarms are the real cost:
f=10% drags every chunk size to ~79.3%, f=20% to 67.79% even at
perfect detection, because each alarm draws recovery risk.
Adaptive granularity (long chunks in free space, short in contact)
saves 34% of calls for 0.51pp only when a monitor is present;
without one it loses 4.13pp. Against the best-success fixed
baseline (h=2, no monitor), monitor + h=8 never wins on success --
it wins on calls (0.27-0.45x at f=0) and false alarms erase both
(-7.6pp at f=5%). The self-evolving skill library pays only when
anomaly types repeat and records are clean: 86.03% at M=2 types
vs 53.19% at M=64 over 20 episodes (50% without), 25% poisoning
cuts M=8 from 68.90% to 59.98%, 50% poisoning erases the gain
entirely, and 50% novelty cuts it to 55.58%.

## Giấy phép

MIT.
