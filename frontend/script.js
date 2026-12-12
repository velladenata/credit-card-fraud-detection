const button = document.getElementById("predict-button");
const result = document.getElementById("result");

const transaction = document.getElementById("transaction");

// Inisialisasi fitur
const requiredFeatures = ["Time", "Amount"];
for (let i = 1; i <= 28; i++) {
  requiredFeatures.push("V" + i);
}

button.addEventListener("click", async function () {
  try {
    // Cek format: input dalam bentuk objek JSON
    const data = JSON.parse(transaction.value);

    // Cek input: tolak data/nilai kosong || data tidak ada objeck || data dalam bentu array
    if (data === null || typeof data !== "object" || Array.isArray(data)) {
      result.textContent =
        "Input harus berupa satu objek JSON berisi fitur transaksi.";
      return;
    }

    // Cek fitur: setiap fitur dari 30 nya
    for (const feature of requiredFeatures) {
      // Cek: keberadaan fitur
      if (!(feature in data)) {
        result.textContent = "Fitur wajib belum tersedia: " + feature;
        return;
      }
      // Cek fitur: tolak null atau teks
      if (!Number.isFinite(data[feature])) {
        result.textContent = "Nilai fitur harus berupa angka valid: " + feature;
        return;
      }

      // Cek fitur Amount dan Time: tolak nilai negatif
      if ((feature == "Time" || feature == "Amount") && data[feature] < 0) {
        result.textContent = "Nilai fitur tidak boleh negatif: " + feature;
        return;
      }
    }

    const response = await fetch("http://127.0.0.1:8000/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        // Mengubah input dari objek menjadi teks JSON
        body: JSON.stringify(data)
    });
    
    if (!response.ok) {
      throw new Error("API mengembalikan status: " + response.status);
    }

    const predictionResult = await response.json();
    const fraudPercent = (predictionResult.fraud_probability * 100).toFixed(2);

    result.textContent = 
      "Hasil: " + predictionResult.label + 
      " | Skor Fraud: " + fraudPercent + "%";

  } catch (error) {
    result.textContent = "Gagal memperoleh transaksi: " + error.message;
  }
});
