Reinforcement Learning ile Kestirimci Bakım (Predictive Maintenance)
Bu proje, endüstriyel makinelerin sensör verilerini kullanarak arızaları önceden tahmin eden ve en uygun bakım zamanını belirleyen bir Pekiştirmeli Öğrenme (Reinforcement Learning) uygulamasıdır.

Çalışmada, AI4I 2020 Predictive Maintenance Dataset verileri kullanılarak makine duruşlarını ve bakım maliyetlerini minimize eden bir Q-Learning ajanı eğitilmiştir.

# Projenin Amacı
Endüstriyel sistemlerde "arıza sonrası bakım" (corrective maintenance) çok maliyetli, "periyodik bakım" (preventive maintenance) ise gereksiz parça değişimine yol açabilmektedir. Bu projede, sensör verilerine dayanarak makinenin durumunu izleyen ve sadece gerektiğinde bakım kararı veren akıllı bir ajan (agent) geliştirmek amaçlanmıştır.

# Yöntem ve Mimari
Proje Python dili kullanılarak geliştirilmiş olup, Gymnasium kütüphanesi temel alınarak özel bir simülasyon ortamı oluşturulmuştur.

1. Algoritma: Q-Learning
Modelden bağımsız (Model-free) bir yaklaşım olan Q-Learning kullanılmıştır. Ajan, bir Q-Tablosu üzerinde durum-aksiyon (state-action) değerlerini tutarak en yüksek ödülü getirecek stratejiyi öğrenir.

2. Durum Uzayı (State Space)
Sürekli (continuous) olan sensör verileri, öğrenme sürecini kolaylaştırmak amacıyla "ayrıklaştırma" (discretization) yöntemiyle 10'ar seviyeli (bins) kategorik verilere dönüştürülmüştür. Model 4 temel sensör verisini takip eder:

Tool Wear (Aşınma): Kesici ucun kullanım süresi (En kritik parametre).

Torque (Tork): Operasyon sırasındaki tork değeri.

Air Temperature: Hava sıcaklığı.

Rotational Speed: Dönüş hızı.

3. Aksiyon Uzayı (Action Space)
Ajanın her adımda alabileceği iki karar vardır:

0 (Wait/Continue): Üretime devam et. (Risk: Makine bozulabilir).

1 (Maintain): Bakım yap. (Sonuç: Aşınma sıfırlanır, ancak bakım maliyeti oluşur).

4. Ödül Fonksiyonu (Reward Function)
Ajanın eğitimi şu ödül/ceza mekanizmasına dayanır:

+1 Puan: Makine sorunsuz çalıştığı her adım için.

-5 Puan: Bakım maliyeti (Gereksiz bakımı önlemek için).

-100 Puan: Makine arızalanırsa (Failure) verilen büyük ceza.

# Dosya Yapısı
train.py: Q-Learning algoritmasının ana eğitim döngüsü. Q-Tablosunun güncellenmesi ve hiperparametreler (Alpha, Gamma, Epsilon) burada tanımlıdır.

env.py: Özel olarak yazdığım MaintenanceEnv ortam sınıfı. Veri setini yükler ve simülasyon mantığını (step, reset) yönetir.

utils.py: Veri işleme ve sürekli verileri ayrıklaştırma (binning) fonksiyonlarını içerir.

visualize.py: Eğitim sonuçlarını (Ödül grafiği, Bakım zamanlaması) görselleştirir.

run_animation.py: Eğitilmiş ajanın kararlarını simüle ederek .gif formatında animasyon oluşturur.

# Sonuçlar
Yapılan eğitimler sonucunda ajan, rastgele kararlar vermek yerine makine sağlığını (Tool Wear) izlemeyi öğrenmiştir. Grafikler incelendiğinde, ajanın makine bozulmadan hemen önce bakım yaparak "Testere Dişi" (Sawtooth) formunda optimum bir bakım stratejisi geliştirdiği görülmektedir.

Eğitilen ajanın (sarı kare) makine sağlığını izlemesi ve karar verme süreci aşağıda görselleştirilmiştir:

![Agent Simulation](output/animation.gif)
*Ajan, aşınma (y ekseni) kritik seviyeye gelene kadar bekler ve bozulmadan hemen önce bakım (kırmızı nokta) yapar.*

1000 bölümlük (episode) eğitim sonucunda ajanın performansı aşağıda sunulmuştur. Grafik, ajanın başlangıçtaki rastgele denemelerden (negatif ödüller), optimum stratejiye (pozitif ve kararlı ödüller) nasıl ulaştığını göstermektedir.

![Learning Curve](output/rewards.png)

# Kurulum ve Çalıştırma
Projeyi çalıştırmak için gerekli kütüphanelerin yüklenmesi gerekmektedir:

Bash

pip install numpy pandas matplotlib gymnasium
Eğitimi Başlatmak İçin
Modeli eğitmek ve Q-Tablosunu oluşturmak için:

Bash

python train.py
Bu işlem sonucunda output klasörüne q_table.pkl dosyası kaydedilecektir.

Sonuçları Görselleştirmek İçin
Eğitim sonrası performans grafiklerini çizdirmek için:

Bash

python visualize.py
Simülasyon Animasyonu
Ajanın nasıl karar verdiğini animasyon olarak görmek için:

Bash

python run_animation.py