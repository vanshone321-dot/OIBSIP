function switchTab(tabId) {
    // Update buttons
    document.querySelectorAll('.tab-btn').forEach(btn => btn.classList.remove('active'));
    event.target.classList.add('active');

    // Update content
    document.querySelectorAll('.tab-content').forEach(content => content.classList.remove('active'));
    document.getElementById(tabId).classList.add('active');
}

document.getElementById('predictBtn').addEventListener('click', async () => {
    const textInput = document.getElementById('messageInput').value.trim();
    if (!textInput) {
        alert('Please enter a message to analyze.');
        return;
    }

    const btn = document.getElementById('predictBtn');
    const btnText = btn.querySelector('.btn-text');
    const loader = btn.querySelector('.loader');
    const resultCard = document.getElementById('resultCard');
    const resultTitle = document.getElementById('resultTitle');
    const resultDesc = document.getElementById('resultDesc');
    const resultIcon = document.querySelector('.result-icon');

    // UI Loading state
    btn.disabled = true;
    btnText.classList.add('hidden');
    loader.classList.remove('hidden');
    
    // Hide previous result
    resultCard.classList.remove('show', 'spam', 'ham');

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ text: textInput })
        });

        const data = await response.json();

        if (response.ok) {
            // Display Result
            if (data.prediction === 'Spam') {
                resultCard.classList.add('spam');
                resultIcon.textContent = '🚨';
                resultTitle.textContent = 'Spam Detected!';
                resultDesc.textContent = 'Our Machine Learning model flagged this message as spam. Be cautious!';
            } else {
                resultCard.classList.add('ham');
                resultIcon.textContent = '✅';
                resultTitle.textContent = 'Looks Safe!';
                resultDesc.textContent = 'This message appears to be normal (Ham).';
            }
            resultCard.classList.add('show');
        } else {
            alert(data.error || 'Something went wrong.');
        }

    } catch (error) {
        console.error('Error:', error);
        alert('Failed to connect to the server.');
    } finally {
        // Reset UI
        btn.disabled = false;
        btnText.classList.remove('hidden');
        loader.classList.add('hidden');
    }
});
