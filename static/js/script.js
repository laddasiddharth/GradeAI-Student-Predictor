document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('predictor-form');
    const resultSection = document.getElementById('result-section');
    const scoreDisplay = document.getElementById('predicted-score');
    const progressCircle = document.getElementById('score-progress');
    const resultStatus = document.getElementById('result-status');

    form.addEventListener('submit', async (e) => {
        e.preventDefault();

        // 1. Validation (Check if all fields are filled)
        const inputs = form.querySelectorAll('input, select');
        let allFilled = true;
        inputs.forEach(input => {
            if (!input.value || input.value === "") {
                allFilled = false;
                input.style.borderColor = "#ff7675"; // Highlight empty fields
            } else {
                input.style.borderColor = ""; // Reset
            }
        });

        if (!allFilled) {
            alert('Please fill out all student profile details to calculate the grade.');
            return;
        }

        // 2. Collect Data
        const formData = {
            age: parseInt(document.getElementById('age').value),
            sex: document.getElementById('sex').value,
            studytime: parseInt(document.getElementById('studytime').value),
            absences: parseInt(document.getElementById('absences').value),
            failures: parseInt(document.getElementById('failures').value),
            G1: parseFloat(document.getElementById('g1').value),
            G2: parseFloat(document.getElementById('g2').value),
            Medu: parseInt(document.getElementById('medu').value)
        };

        // 2. Visual Loading State
        const btn = form.querySelector('.predict-btn');
        btn.disabled = true;
        btn.querySelector('span').textContent = 'Predicting...';
        resultSection.classList.add('hidden');

        try {
            // 3. API Call
            const response = await fetch('/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(formData)
            });

            const result = await response.json();

            if (result.success) {
                // 4. Update UI with result
                showResult(parseFloat(result.prediction), result.certainty);
            } else {
                alert('Error: ' + result.error);
            }
        } catch (error) {
            console.error('Fetch error:', error);
            alert('Could not connect to the model server.');
        } finally {
            btn.disabled = false;
            btn.querySelector('span').textContent = 'Calculate Grade';
        }
    });

    function showResult(score, certainty) {
        resultSection.classList.remove('hidden');
        
        // Update certainty text
        document.getElementById('accuracy-note').textContent = `Prediction Certainty: ${certainty} (Tree Consensus)`;

        // Count up animation for score
        animateValue(scoreDisplay, 0, score, 1500);

        // Progress circle animation
        // Circumference is 2*pi*r = 2 * 3.14 * 45 ≈ 283
        const circumference = 283;
        const offset = circumference - (score / 20) * circumference;
        
        // Trigger reflow to restart animation if needed
        progressCircle.style.strokeDashoffset = circumference;
        setTimeout(() => {
            progressCircle.style.strokeDashoffset = offset;
        }, 10);

        // Dynamic status text based on Portuguese 0-20 academic scale
        if (score >= 18) {
            resultStatus.textContent = "Outstanding (Grade A+)";
            resultStatus.style.color = "#55efc4";
        } else if (score >= 16) {
            resultStatus.textContent = "Very Good (Grade A)";
            resultStatus.style.color = "#55efc4";
        } else if (score >= 14) {
            resultStatus.textContent = "Good (Grade B)";
            resultStatus.style.color = "#81ecec";
        } else if (score >= 12) {
            resultStatus.textContent = "Satisfactory (Grade C)";
            resultStatus.style.color = "#ffeaa7";
        } else if (score >= 10) {
            resultStatus.textContent = "Sufficient (Grade D)";
            resultStatus.style.color = "#fab1a0";
        } else {
            resultStatus.textContent = "Insufficient (Grade F)";
            resultStatus.style.color = "#ff7675";
        }
    }

    function animateValue(obj, start, end, duration) {
        let startTimestamp = null;
        const step = (timestamp) => {
            if (!startTimestamp) startTimestamp = timestamp;
            const progress = Math.min((timestamp - startTimestamp) / duration, 1);
            const current = (progress * (end - start) + start).toFixed(1);
            obj.innerHTML = current;
            if (progress < 1) {
                window.requestAnimationFrame(step);
            }
        };
        window.requestAnimationFrame(step);
    }
});
