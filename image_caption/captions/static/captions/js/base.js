document.getElementById('captionForm').onsubmit = function(e) {
    e.preventDefault();

    const files = Array.from(document.getElementById('media').files);
    if (!files.length) return;

    const maxImages = Number(this.dataset.maxImages);
    const videos = files.filter(file => file.type.startsWith('video/'));
    if (videos.length && files.length > 1) {
        alert('Please choose either one video or only images.');
        return;
    }
    if (files.length > maxImages) {
        alert(`Please choose at most ${maxImages} images.`);
        return;
    }

    const type = videos.length ? 'video' : 'image';
    const form = new FormData(this);
    form.delete('image');
    files.forEach(file => form.append(type, file));

    // Show loading, hide button
    document.getElementById('generateBtn').style.display = 'none';
    document.getElementById('loadingMessage').style.display = 'inline';

    fetch("/generate-caption/", {
        method: "POST",
        body: form,
        headers: {
            'X-CSRFToken': getCookie('csrftoken')
        }
    })
    .then(res => res.json())
    .then(data => {
        if (data.status === 'success') {
            document.getElementById('captionText').innerText = data.caption;
            document.getElementById('captionNote').innerText = data.note || '';
            showPreview(files, type);
            document.getElementById('result').style.display = 'block';
        } else {
            alert(data.message);
        }
    })
    .catch(err => {
        alert('Something went wrong! ' + err);
    })
    .finally(() => {
        document.getElementById('generateBtn').style.display = 'inline';
        document.getElementById('loadingMessage').style.display = 'none';
    });
};

// The preview comes from the browser, because the server does not keep the files
function showPreview(files, type) {
    const preview = document.getElementById('mediaPreview');
    preview.querySelectorAll('img, video').forEach(old => URL.revokeObjectURL(old.src));
    preview.replaceChildren(...files.map(file => {
        const element = document.createElement(type === 'image' ? 'img' : 'video');
        element.src = URL.createObjectURL(file);
        element.style.maxWidth = '400px';
        if (type === 'image') {
            element.className = 'img-fluid me-2 mb-2';
            element.alt = file.name;
        } else {
            element.controls = true;
        }
        return element;
    }));
}

// CSRF helper
function getCookie(name) {
    let cookieValue = null;
    if (document.cookie && document.cookie !== '') {
        const cookies = document.cookie.split(';');
        for (let i = 0; i < cookies.length; i++) {
            const cookie = cookies[i].trim();
            if (cookie.substring(0, name.length + 1) === (name + '=')) {
                cookieValue = decodeURIComponent(cookie.substring(name.length + 1));
                break;
            }
        }
    }
    return cookieValue;
}
