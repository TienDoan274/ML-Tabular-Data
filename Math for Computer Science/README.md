
## 1. Exploratory Data Analysis

* Trước khi xây dựng mô hình Machine learning, cần phải tiền xử lý dữ liệu cũng như phân tích để hiểu rõ dữ liệu. Thông qua bài tập này, ta được làm việc với hai bộ dữ liệu quen thuộc trong lĩnh vực ML là Iris và Penguins để thực hành các kỹ thuật phân tích dữ liệu khám phá.

* Có nhiều cách để trực quan hóa dữ liệu như scatter plot để xem mối quan hệ giữa các biến, histogram để xem phân phối của dữ liệu, hay pair plot để xem tất cả các mối quan hệ cùng lúc. Những biểu đồ này giúp ta phát hiện các mối liên hệ hay sự tương quan giữa các đặc trưng với nhau, qua đó hiểu rõ dữ liệu hơn.

* Sau khi phân tích dữ liệu, ta thử build mô hình Decision Tree để phân loại các loài chim cánh cụt. Một điều quan trọng là phải chia dữ liệu thành tập train và tập test. Tập train dùng để huấn luyện mô hình, còn tập test dùng để đánh giá xem mô hình có hoạt động tốt trên dữ liệu mới hay không. 

Khi thử nghiệm với tham số max_depth của Decision Tree, ta có thể thấy 1 hiện tượng khá thú vị và phổ biến trong ML đó là overfitting(khi model học quá kỹ tập train và không còn dự đoán chuẩn trên dữ liệu mới). Khi max_depth tăng từ 1 đến 4, độ chính xác trên cả tập train và test đều tăng lên. Nhưng khi max_depth tiếp tục tăng quá 4, độ chính xác trên tập train vẫn tăng (thậm chí đạt 100%) nhưng độ chính xác trên tập test lại bắt đầu giảm. Ở đây tập test có thể được xem tương tự như một tập validation, ta có thể thử nghiệm train với nhiều bộ số khác nhau và sử dụng phương pháp đạt độ chính xác cao nhất trên tập validation này.
## 2. Linear Regression với bộ dữ liệu Boston Housing

Linear Regression(Hồi quy tuyến tính) là một trong những phương pháp cơ bản nhất cho một bài toán đặc trưng trong học máy, dùng để dự đoán một giá trị số dựa trên mối quan hệ tuyến tính giữa các biến đầu vào và biến đầu ra. Trong bài tập này, ta đã thử nghiệm ba cách khác nhau để giải bài toán hồi quy tuyến tính.

Cách đầu tiên là Normal Equation, đây là cách giải trực tiếp bằng công thức toán học. Ưu điểm của cách này là luôn tìm được nghiệm tối ưu (nếu có), nhưng nhược điểm là tính toán tốn kém khi dữ liệu lớn.

Cách thứ hai là Gradient Descent, đây là phương pháp lặp để tìm nghiệm. Ý tưởng là bắt đầu từ một điểm ngẫu nhiên, rồi từng bước di chuyển theo hướng làm giảm sai số nhất. Tốc độ di chuyển được gọi là learning rate. Nếu learning rate quá lớn, ta có thể "nhảy qua" điểm tối ưu. Nếu quá nhỏ, sẽ mất rất nhiều thời gian mới đến được điểm tối ưu. Vì vậy việc chọn learning rate phù hợp rất quan trọng. 

Cách thứ ba là Stochastic Gradient Descent (SGD), khác với Gradient Descent là thay vì cập nhật sau khi xem hết tất cả dữ liệu, SGD cập nhật sau mỗi mẫu dữ liệu. Cách này nhanh hơn với dữ liệu lớn nhưng kết quả có thể không ổn định bằng.

Khi thử nghiệm với dữ liệu Boston Housing, ta nhận thấy một điều quan trọng: việc chuẩn hóa dữ liệu có ảnh hưởng rất lớn đến kết quả. Với dữ liệu chưa chuẩn hóa, Gradient Descent và SGD cho kết quả kém hơn nhiều so với Normal Equation. Nhưng sau khi chuẩn hóa dữ liệu (đưa các biến về cùng một thang đo), cả ba phương pháp đều cho kết quả tương đương nhau. Điều này đặc biệt rõ ràng khi làm việc với nhiều biến đầu vào.

Để đánh giá chất lượng mô hình, ta sử dụng các chỉ số như MAE (sai số trung bình tuyệt đối), MSE (sai số bình phương trung bình), và R² (hệ số xác định). R² cho biết mô hình giải thích được bao nhiêu phần trăm phương sai của dữ liệu. R² càng gần 1 thì mô hình càng tốt. R² bằng 0 nghĩa là mô hình không tốt hơn việc dự đoán bằng giá trị trung bình. R² âm nghĩa là mô hình còn tệ hơn cả việc dự đoán bằng giá trị trung bình.

## 3. ĐÁNH ĐỔI BIAS-VARIANCE

Một trong những vấn đề quan trọng nhất trong học máy là tìm được sự cân bằng giữa bias và variance. Bias là lỗi do mô hình quá đơn giản, không thể học được các patterns phức tạp trong dữ liệu. Variance là lỗi do mô hình quá nhạy cảm với những thay đổi nhỏ trong dữ liệu huấn luyện.

Trong bài tập này, ta đã thực nghiệm với Polynomial Regression để minh họa rõ ràng vấn đề này. ta tạo ra dữ liệu từ hàm sin(1 + x²) cộng thêm một chút nhiễu ngẫu nhiên, rồi thử huấn luyện các mô hình đa thức với bậc từ 1 đến 9.

Khi dùng ít dữ liệu (chỉ 10 điểm), ta thấy rõ hiện tượng: với mô hình đơn giản (bậc thấp), sai số trên cả tập train và test đều cao - đây là high bias hay underfitting. Khi tăng độ phức tạp lên, sai số trên tập train giảm xuống rất nhiều nhưng sai số trên tập test lại tăng lên - đây là high variance hay overfitting. Mô hình đã học quá kỹ những chi tiết cụ thể của tập train mà không học được pattern tổng quát.

Khi tăng số lượng dữ liệu lên 100 và 1000 điểm, tình hình thay đổi đáng kể. Với nhiều dữ liệu hơn, ngay cả những mô hình phức tạp (bậc cao) cũng có thể tổng quát hóa tốt. Khoảng cách giữa sai số trên tập train và tập test cũng nhỏ hơn nhiều.

Từ các thực nghiệm này, ta rút ra được một số bài học quan trọng. Khi tăng độ phức tạp của mô hình, bias sẽ giảm vì mô hình có thể học được nhiều patterns phức tạp hơn, nhưng variance sẽ tăng vì mô hình dễ bị overfitting. Ngược lại, khi tăng kích thước tập dữ liệu, cả bias và variance đều giảm vì mô hình có nhiều mẫu đa dạng hơn để học patterns tổng quát thay vì chi tiết cụ thể.

Vì vậy, trong thực tế, ta cần tìm được điểm cân bằng: mô hình đủ phức tạp để học được patterns quan trọng nhưng không quá phức tạp đến mức overfitting. Và quan trọng hơn, việc có nhiều dữ liệu chất lượng sẽ giúp mô hình học tốt hơn và ổn định hơn.

